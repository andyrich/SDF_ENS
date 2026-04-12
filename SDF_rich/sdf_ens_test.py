import os
import shutil
import sys
from pathlib import Path
from pprint import pformat

import flopy as fp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import pyemu

import flopy
from flopy.utils.sfroutputfile import SfrFile



# -----------------------------------------------------------------------------
# Main declarations (paths, MODFLOW exe, run parameters)
# -----------------------------------------------------------------------------

exe_name = "mf2005"
root = None
download_model = False
data_path = Path(os.path.dirname(__file__))
workspace = os.path.join(os.path.dirname(__file__), "SDF")
mpl.rcParams["figure.figsize"] = (11, 8.5)
file_names = [
    "test1tr.ba6",
    "test1tr.dis",
    "test1tr.evt",
    "test1tr.gag",
    "test1tr.ghb",
    "test1tr.gitcbc",
    "test1tr.githds",
    "test1tr.lpf",
    "test1tr.nam",
    "test1tr.oc",
    "test1tr.rch",
    "test1tr.sfr",
    "test1tr.sip",
    "test1tr.wel",
]

nruns = 200
nwells = 75
pump_multiplier = -100
base_q = 10

scenarios = {
    "Normal_Dist": lambda shape: np.abs(np.random.normal(0.5, 0.2, shape)),
}


def write_wel(layer, ids, qs):
    p1 = [
        "<replace> -1  \n".replace("<replace>", f"{len(ids)}"),
    ]
    p2 = [
        "<replace> 0  \n".replace("<replace>", f"{len(ids)}"),
    ]

    p3 = []
    for kij, q in zip(ids, qs):
        k = layer
        i = kij[0]
        j = kij[1]
        p3.append(f"   {k+1} {i+1} {j+1} {q:0.10f}\n")

    p4 = ["-1\n", "-1\n", "-1\n"]
    out = "".join(p1 + p2 + p3 + p4)
    return out


def get_flow(ws):
    sfr_outfile = os.path.join(ws, "test1tr.flw")
    sfrout = SfrFile(sfr_outfile)
    df = sfrout.get_dataframe()
    df = df.groupby(["row", "column"]).sum().loc[:, ["Qaquifer"]]
    return df


def run_a_well_just(layer, cellid, newq, i, workspace, cwd):
    with open(os.path.join(workspace, "test1tr.wel"), "w") as ofp:
        ofp.write(write_wel(layer, cellid, newq))
    ws = os.path.abspath(workspace)
    os.chdir(workspace)
    os.system("mf2005 test1tr.nam > nul")
    os.chdir(cwd)
    sfq = get_flow(ws)
    sfq.columns = [i]
    return sfq


def calculate_k_and_sdf(Q, S, lambda_reg=1e-3):
    """
    Solves for the sensitivity matrix K and the SDF for every cell with ridge regularization.
    """
    N = Q.shape[1]

    Q_tilde = np.mean(Q, axis=1, keepdims=True)
    S_tilde = np.mean(S, axis=1, keepdims=True)
    Q_diff = Q - Q_tilde
    S_diff = S - S_tilde

    Q = np.sqrt(1 / (N - 1)) * Q_diff
    S = np.sqrt(1 / (N - 1)) * S_diff

    # full_matrices=False: Vh is (k, n) with k=min(m,n), same length as Sq — required for sv_mask
    Uq, Sq, Vq = np.linalg.svd(Q, full_matrices=False)

    # sv_mask = Sq / Sq[0] > 0.3
    # Sq = Sq[sv_mask]
    # Uq = Uq[:, sv_mask]
    # Vq = Vq[sv_mask, :]

    # Q = Uq @ diag(Sq) @ Vq  (numpy: Vq is Vh). Moore–Penrose: Q+ = Vq.T @ Σ+ @ Uq.T
    # Truncate singular triplets by cumulative energy in **Sq** (do not overwrite response matrix S).
    threshold = 0.85
    squared_sq = Sq**2
    total_energy = np.sum(squared_sq)
    cumulative_energy = np.cumsum(squared_sq) / total_energy
    k_e = int(np.searchsorted(cumulative_energy, threshold)) + 1
    k_e = max(1, min(k_e, len(Sq)))
    Sq = Sq[:k_e]
    Uq = Uq[:, :k_e]
    Vq = Vq[:k_e, :]

    sq_plus = 1.0 / Sq
    q_pinv = Vq.T @ np.diag(sq_plus) @ Uq.T
    K = S @ q_pinv

    SDF = np.sum(K, axis=0)

    return K, SDF


def generate_gaussian_field(x, y, correlation_length, std, names, nreal=5):
    if names is None:
        names = [f"par{i}" for i in range(len(x))]

    tmp_pst = pyemu.pst_utils.generic_pst(names)
    tmp_pst.parameter_data["partrans"] = "none"
    tmp_pst.parameter_data["parval1"] = 0.0

    v = pyemu.geostats.ExpVario(a=correlation_length, contribution=std)
    gs = pyemu.geostats.GeoStruct(variograms=v)
    cov = gs.covariance_matrix(x, y, names=names)
    pe = pyemu.ParameterEnsemble.from_gaussian_draw(
        pst=tmp_pst,
        cov=cov,
        num_reals=nreal,
    )
    df = pe._df

    if 0:  # todo: remove
        arr = df.values
        mask = arr < 0
        neg_values = arr[mask]

        a1 = max(neg_values)
        b1 = min(neg_values)
        a2 = 0
        b2 = -1 * (1 - 1e-4)
        x_new = a2 + (neg_values - a1) * (b2 - a2) / (b1 - a1)
        arr[mask] = x_new
        arr = arr + 1
        df = pd.DataFrame(arr, columns=df.columns)
        del pe, tmp_pst, cov, gs, v, arr, mask, x_new
    return df


def main():

    os.makedirs(workspace, exist_ok=True)

    if download_model:
        for fname in file_names:
            pooch.retrieve(
                url=f"https://github.com/modflowpy/flopy/raw/develop/examples/data/mf2005_test/{fname}",
                fname=fname,
                path=data_path / "sdf_base",
                known_hash=None,
            )

    shutil.copytree(data_path / "sdf_base", workspace, dirs_exist_ok=True)
    print(f"running in directory: {workspace}")

    m = flopy.modflow.Modflow.load(
        "test1tr.nam",
        version="mf2005",
        exe_name=exe_name,
        model_ws=workspace,
    )

    success, buff = m.run_model(silent=True, report=True)
    assert success, pformat(buff)

    x_centers = m.modelgrid.xcellcenters
    y_centers = m.modelgrid.ycellcenters
    index=pd.MultiIndex.from_product(
            [list(range(m.dis.nrow)), list(range(m.dis.ncol))],
            names=["i", "j"],
        )
    ii = index.get_level_values("i").to_numpy(dtype=np.intp, copy=False)
    jj = index.get_level_values("j").to_numpy(dtype=np.intp, copy=False)
    cx = x_centers[ii, jj]
    cy = y_centers[ii, jj]
    ibound = m.bas6.ibound.array[0,ii,jj]
    # create a function that compute cell center coordinates


    gaussian_fields = generate_gaussian_field(cx,
                                              cy,
                                            1000000.0,
                                            1.0, None, nruns)
    random_vals = gaussian_fields.values.T                                         
    # # Fourier random fields
    v = pyemu.utils.geostats.ExpVario(a=75000, contribution=1.0)
    gs = pyemu.utils.geostats.GeoStruct(variograms=v, nugget=0.0)
    ss = pyemu.utils.geostats.SpecSim2d(delx=m.dis.delr.array, dely=m.dis.delc.array, geostruct=gs)
    fields = ss.draw_arrays(num_reals=nruns, mean_value=0)
    fields = fields.reshape(nruns, -1)
    random_vals = fields.T

    #
    
    
    mu, sigma = 0.5, 0.2 # roughly between [0,1] 
    random_vals = mu + sigma * random_vals
    random_vals = np.clip(random_vals, 1e-4, 1)
    random_vals = ibound[:,np.newaxis] * random_vals
    #plt.scatter(cx, cy, c = random_vals[:,0])
    df_runs = pd.DataFrame(index=index,
        data= random_vals #np.random.random((m.dis.nrow * m.dis.ncol, nruns)),
    )
    df_runs = df_runs * pump_multiplier

    sfr = m.sfr
    sfr = pd.DataFrame(sfr.reach_data).loc[:, ["i", "j"]]
    _sfrind = pd.MultiIndex.from_frame(sfr)
    print(df_runs.head())

    print(f"number of runs: {nruns}")
    print(f"number of cells: {(m.dis.nrow * m.dis.ncol)}")

    df_runs_base = df_runs
    cwd = os.path.dirname(os.path.abspath(__file__))

    print(f"df_runs:{df_runs.head()}")

    base = run_a_well_just(
        0,
        df_runs_base.index,
        df_runs_base.iloc[:, 0].values * 0 - base_q,
        0,
        workspace,
        cwd,
    )
    print(base.head())

    for name, func in scenarios.items():
        print(f"\n--- Processing Scenario: {name} ---")

        df_runs_i = df_runs.copy()

        fig_dist, ax_dist = plt.subplots(figsize=(6, 4))
        df_runs_i.values.flatten()
        ax_dist.hist(df_runs_i.values.flatten(), bins=30, color="skyblue", edgecolor="black")
        ax_dist.set_title(f"Pumping Distribution: {name}")
        ax_dist.set_xlabel("Random Value Multiplier")
        ax_dist.set_ylabel("Frequency")
        plt.savefig(f"Dist_{name}.png")
        plt.close(fig_dist)
        print(f"Saved distribution plot: Dist_{name}.png")

        #df_runs_i = df_runs_i * pump_multiplier - base_q

        # base = run_a_well_just(
        #     0,
        #     df_runs_i.index,
        #     df_runs_i.iloc[:, 0].values * 0 - base_q,
        #     0,
        #     workspace,
        #     cwd,
        # )

        depl_all = []
        lay = 0
        for c, q in df_runs_i.items():
            flowq = run_a_well_just(lay, df_runs_i.index, q, i=c, workspace=workspace, cwd=cwd)
            depl_all.append(flowq)

        S = pd.concat(depl_all, axis=1)

        Q_vals = df_runs_i.copy()
        K_matrix, cell_SDFs = calculate_k_and_sdf(Q_vals.values, S.values, lambda_reg=1e-2)

        # c = K_matrix.sum(axis = 0)
        # plt.figure()
        # plt.imshow(c.reshape(m.nrow, m.ncol))
        # plt.scatter(sfr['j'], sfr['i'])

        qp = pd.DataFrame(index=df_runs_i.index, columns=["S"], data=cell_SDFs)

        print(qp.describe())
        hi = np.percentile(qp.values, 95)
        lo = np.percentile(qp.values, 5)
        zeros = np.zeros((m.dis.nrow, m.dis.ncol)) * np.nan
        zeros[qp.reset_index().i.values, qp.reset_index().j.values] = qp.loc[:, "S"].values

        fig, ax = plt.subplots(1, 1, figsize=(9, 8))
        mm = fp.plot.PlotMapView(model=m, ax=ax)
        mm.plot_bc("SFR", plotAll=True, color="blue")
        cb = mm.plot_array(zeros, vmin=lo, vmax=hi, cmap="magma")
        mm.plot_grid(lw=0.5, color="0.5")
        ax.set_title(f"SDF Map - Scenario: {name}")
        plt.colorbar(cb, ax=ax)
        mm.plot_bc("SFR", plotAll=True, color="blue", alpha=0.5)
        ax.axis("off")

        plt.savefig(f"SDF_{name}.png")
        print(f"Saved: SDF_{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
