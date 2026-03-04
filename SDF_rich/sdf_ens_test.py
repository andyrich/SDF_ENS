import glob
import os
import shutil
import sys
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory

import flopy as fp
# import git
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch

import flopy
import flopy.utils.binaryfile as bf
from flopy.utils.sfroutputfile import SfrFile

mpl.rcParams["figure.figsize"] = (11, 8.5)

print(sys.version)
print(f"numpy version: {np.__version__}")
print(f"pandas version: {pd.__version__}")
print(f"matplotlib version: {mpl.__version__}")
print(f"flopy version: {flopy.__version__}")
import numpy as np
# -

# Set name of MODFLOW exe
#  assumes executable is in users path statement
exe_name = "mf2005"

root = None

data_path =  Path.cwd()

# # #### copy over the example files to the working directory
# temporary directory
workspace = 'SDF'
os.makedirs(workspace,exist_ok= True)

file_names = [
    # "test1ss.ba6",
    # "test1ss.dis",
    # "test1ss.evt",
    # "test1ss.gag",
    # "test1ss.ghb",
    # "test1ss.lpf",
    # "test1ss.nam",
    # "test1ss.oc",
    # "test1ss.rch",
    # "test1ss.sfr",
    # "test1ss.sip",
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
for fname in file_names:
    pooch.retrieve(
        url=f"https://github.com/modflowpy/flopy/raw/develop/examples/data/mf2005_test/{fname}",
        fname=fname,
        path=data_path / "sdf_base",
        known_hash=None,
    )

shutil.copytree(data_path / "sdf_base", workspace, dirs_exist_ok=True)
print(f"running in directory: {workspace}")
# -

# ### Load example dataset, skipping the SFR package

m = flopy.modflow.Modflow.load(
    "test1tr.nam",
    version="mf2005",
    exe_name=exe_name,
    model_ws=workspace,
)


success, buff = m.run_model(silent=True, report=True)
assert success, pformat(buff)

def write_wel(layer,ids, qs):
    p1 = [

    '<replace> -1  \n'.replace("<replace>",f"{len(ids)}")]
    p2 = [
    '<replace> 0  \n'.replace("<replace>",f"{len(ids)}")]

    p3 = []
    for kij, q in zip(ids, qs):
        # k = kij[0]
        k = layer
        i = kij[0]
        j = kij[1]
        p3.append(f'   {k+1} {i+1} {j+1} {q:0.10f}\n')

    p4 = ['-1\n','-1\n','-1\n']
    # out = p1 + p2 + p3 + p4
    out = ''.join(p1 + p2 + p3+p4)
    # print(out)
    return out



def get_flow(ws):
    # ### Load SFR formated water balance output into pandas dataframe using the `SfrFile` class

    sfr_outfile = os.path.join(ws, "test1tr.flw")
    sfrout = SfrFile(sfr_outfile)
    df = sfrout.get_dataframe()
    df = df.groupby(["row", "column"]).sum().loc[:,['Qout']]

    return df

# number of ensembles:
nruns = 30
# number of wells to be randomly sampled from the model grid
nwells = 75
pump_multiplier = -1000
base_q = 10

# create an array of random pumping values for ALL wells
df_runs = pd.DataFrame(index = pd.MultiIndex.from_product([list(range(m.dis.nrow)), list(range(m.dis.ncol))],
                                                    names=[ "i", "j"]),
                 data = np.random.random((m.dis.nrow *  m.dis.ncol,nruns)))


df_runs = df_runs*pump_multiplier


#remove wells with locations at sfr
sfr = m.sfr
sfr = pd.DataFrame(sfr.reach_data).loc[:,['i','j']]
sfrind = pd.MultiIndex.from_frame(sfr)
df_runs = df_runs.reindex(df_runs.index.difference(sfrind))
print(df_runs.head())

#in order to have all runs include the pumping from base case:
df_runs = df_runs-base_q

print(f"number of runs: {nruns}")
print(f"number of cells: {(m.dis.nrow *  m.dis.ncol)}")

#randomly sample nwells from the model grid
df_runs_base = df_runs.sample(n=nwells)

# Define >5 different random pumping scenarios
scenarios = {
    "Uniform_Low": lambda shape: np.random.uniform(0.1, 0.5, shape),
    "Uniform_High": lambda shape: np.random.uniform(0.5, 1.0, shape),
    "Normal_Dist": lambda shape: np.abs(np.random.normal(0.5, 0.2, shape)),
    "Exponential": lambda shape: np.random.exponential(0.5, shape),
    "Beta_Dist": lambda shape: np.random.beta(2, 5, shape),
    "Gamma_Dist": lambda shape: np.random.gamma(2, 0.2, shape)
}


cwd = os.getcwd()

#randomly sample nwells from the model grid

# df_runs = df_runs.sample(n = nwells)

print(f"df_runs:{df_runs.head()}")
# os.chdir(runpath)

def run_a_well_just(layer, cellid, newq,  i):
    # print(f'running layer = {layer}, cellid = {cellid}\r', end='')
    with open(os.path.join(workspace , 'test1tr.wel'),'w') as ofp:
        ofp.write(write_wel(layer, cellid, newq))
    os.chdir(workspace)
    os.system('mf2005 test1tr.nam > nul')
    os.chdir(cwd)
    sfq  = get_flow(workspace)
    sfq.columns = [i]
    sfq = sfq/newq.sum()

    return sfq

#base sfr flows with q = base_q
base = run_a_well_just(0, df_runs_base.index, df_runs_base.iloc[:,0].values*0-base_q, 0)
print(base.head())



def calculate_k_and_sdf(Q, S, lambda_reg=1e-3):
    """
    Solves for the sensitivity matrix K and the SDF for every cell with ridge regularization.
    """
    N = Q.shape[1]

    # Center the matrices
    Q_tilde = np.mean(Q, axis=1, keepdims=True)
    S_tilde = np.mean(S, axis=1, keepdims=True)
    Q_diff = Q - Q_tilde
    S_diff = S - S_tilde

    # Compute Covariance Matrices
    C_QQ = (1 / N) * (Q_diff @ Q_diff.T)
    C_SQ = (1 / N) * (S_diff @ Q_diff.T)

    # 5. Add Ridge Regularization to stabilize the inversion
    # This prevents extreme values by penalizing large coefficients in K
    ridge = lambda_reg * np.trace(C_QQ) / Q.shape[0] * np.eye(C_QQ.shape[0])

    # Solve for K: K = C_SQ * inv(C_QQ + ridge)
    K = C_SQ @ np.linalg.inv(C_QQ + ridge)

    # 6. Get SDF for every cell
    SDF = np.sum(K, axis=0)

    return K, SDF

# Loop through scenarios
for name, func in scenarios.items():
    print(f"\n--- Processing Scenario: {name} ---")

    # Generate random values for this scenario
    random_vals = func((nwells, nruns))
    df_runs_i = pd.DataFrame(index=df_runs_base.index, data=random_vals)

    # Plot the distribution of the random pumping values for this scenario
    fig_dist, ax_dist = plt.subplots(figsize=(6, 4))
    df_runs_i.values.flatten()
    ax_dist.hist(df_runs_i.values.flatten(), bins=30, color='skyblue', edgecolor='black')
    ax_dist.set_title(f"Pumping Distribution: {name}")
    ax_dist.set_xlabel("Random Value Multiplier")
    ax_dist.set_ylabel("Frequency")
    plt.savefig(f'Dist_{name}.png')
    plt.close(fig_dist)
    print(f"Saved distribution plot: Dist_{name}.png")

    df_runs_i = df_runs_i * pump_multiplier - base_q

    # Base sfr flows with q = -base_q (calculated once or per scenario if base changes)
    base = run_a_well_just(0, df_runs_i.index, df_runs_i.iloc[:, 0].values * 0 - base_q, 0)

    depl_all = []
    lay = 0
    for c, q in df_runs_i.items():
        flowq = run_a_well_just(lay, df_runs_i.index, q, i=c)
        depl_all.append(flowq)

    S = pd.concat(depl_all, axis=1)
    S = S.add(base.loc[:, 0], axis='index')

    Q_vals = df_runs_i.copy()
    # print(S.head())
    # print(Q_vals.head())
    # Calculate SDF
    # K_matrix, cell_SDFs = calculate_k_and_sdf(Q_vals.values, S.values)

    # Example usage with the updated function:
    K_matrix, cell_SDFs = calculate_k_and_sdf(Q_vals.values, S.values, lambda_reg=1e-2)
    qp = pd.DataFrame(index=df_runs_i.index, columns=["S"], data=cell_SDFs)

    print(qp.describe())
    hi = np.percentile(qp.values, 95)
    lo = np.percentile(qp.values, 5)
    # Prepare for plotting
    zeros = np.zeros((m.dis.nrow, m.dis.ncol))*np.nan
    zeros[qp.reset_index().i.values, qp.reset_index().j.values] = qp.loc[:, 'S'].values

    # Plotting SDF Map
    fig, ax = plt.subplots(1, 1, figsize=(9, 8))
    mm = fp.plot.PlotMapView(model=m, ax=ax)
    mm.plot_bc('SFR', plotAll=True, color='blue')
    cb = mm.plot_array(zeros, vmin=lo, vmax=hi, cmap='magma')
    mm.plot_grid(lw=0.5, color="0.5")
    ax.set_title(f"SDF Map - Scenario: {name}")
    plt.colorbar(cb, ax=ax)
    ax.axis('off')

    plt.savefig(f'SDF_{name}.png')
    print(f"Saved: SDF_{name}.png")
    plt.close(fig)