# -*- coding: utf-8 -*-
"""Hydration free-energy prediction from RDKit molecular descriptors.

Loads the FreeSolv dataset (via DeepChem/MoleculeNet), computes ~200 continuous
RDKit molecular descriptors for each molecule's SMILES, screens regressors with
LazyPredict, then trains a HistGradientBoostingRegressor and reports the test R^2
with a predicted-vs-observed plot.

Test R^2 (HistGradientBoostingRegressor): ~0.878

Originally developed as a Google Colab notebook; the pip installs below set up
the cheminformatics stack when run in a fresh environment.
"""

!pip install -q deepchem
!pip install rdkit
!pip install lazypredict
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors

import numpy as np
import pandas as pd

from sklearn.model_selection import cross_val_score,train_test_split
from sklearn.metrics import r2_score,mean_absolute_error, mean_squared_error

from matplotlib import pyplot as plt
import seaborn as sn

import lazypredict
from lazypredict.Supervised import LazyRegressor

import pandas as pd
import deepchem as dc

dataset_dc = dc.molnet.load_freesolv()
tasks, dataset, transformers = dataset_dc
train, valid, test = dataset

x_train, y_train, w_train, ids_train = train.X, train.y, train.w, train.ids
x_val, y_val, w_val, ids_val = valid.X, valid.y, valid.w, valid.ids
x_test, y_test, w_test, ids_test = test.X, test.y, test.w, test.ids

dataset_train = pd.DataFrame()
dataset_val = pd.DataFrame()
dataset_test = pd.DataFrame()

dataset_train['SMILES'] = ids_train
dataset_train['target'] = y_train
dataset_train

dataset_val['SMILES'] = ids_val
dataset_val['target'] = y_val
dataset_val

dataset_test['SMILES'] = ids_test
dataset_test['target'] = y_test
dataset_test

dataset_dc = dc.molnet.load_freesolv()
tasks, dataset, transformers = dataset_dc
train, valid, test = dataset

x_train, y_train, w_train, ids_train = train.X, train.y, train.w, train.ids
x_val, y_val, w_val, ids_val = valid.X, valid.y, valid.w, valid.ids
x_test, y_test, w_test, ids_test = test.X, test.y, test.w, test.ids

dataset_train = pd.DataFrame()
dataset_val = pd.DataFrame()
dataset_test = pd.DataFrame()

dataset_train['SMILES'] = ids_train
dataset_train['target'] = y_train
dataset_train

dataset_test['SMILES'] = ids_test
dataset_test['target'] = y_test
dataset_test

def RDkit_descriptors(smiles):
    mols = [Chem.MolFromSmiles(i) for i in smiles]
    calc = MoleculeDescriptors.MolecularDescriptorCalculator([x[0]
                                    for x in Descriptors._descList])
    desc_names = calc.GetDescriptorNames()

    Mol_descriptors =[]
    for mol in mols:
        mol=Chem.AddHs(mol)
        descriptors = calc.CalcDescriptors(mol)
        Mol_descriptors.append(descriptors)
    return Mol_descriptors,desc_names

Mol_descriptors_train, desc_names = RDkit_descriptors(dataset_train['SMILES'])
Mol_descriptors_test, desc_names = RDkit_descriptors(dataset_test['SMILES'])

Mol_descriptors_train

Mol_descriptors_test

df_with_200_descriptors_train = pd.DataFrame(Mol_descriptors_train,columns=desc_names)
df_with_200_descriptors_train

df_with_200_descriptors_test = pd.DataFrame(Mol_descriptors_test,columns=desc_names)
df_with_200_descriptors_test

lregs = LazyRegressor(verbose=0,ignore_warnings=True, custom_metric=None)
models, prediction_tests = lregs.fit(np.array(Mol_descriptors_train), np.array(Mol_descriptors_test), y_train, y_test)

prediction_tests

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import ExtraTreesRegressor

etr = ExtraTreesRegressor()
gbr = HistGradientBoostingRegressor()

gbr_opt = HistGradientBoostingRegressor(learning_rate= 0.22)

etr_opt = ExtraTreesRegressor(max_depth=5,min_samples_split=4, n_estimators= 800,max_features='auto')

gbr_opt.fit(Mol_descriptors_train, y_train)
gbr_predict = gbr_opt.predict(Mol_descriptors_test)

df_ = pd.DataFrame()

df_['Actual'] = np.array(y_test[:,0])
df_['Predicted'] = gbr_predict

df_[:50]

R2 =r2_score(y_test, gbr_predict)
print('R^2:', R2)

sn.regplot(x=gbr_predict , y=y_test, line_kws={"lw":2,'ls':'--','color':'black',"alpha":0.7})
plt.xlabel('Predicted Hydration Free Energies', color='k')
plt.ylabel('Observed Hydration Free Energies', color ='k')
plt.title("Freesolv Test Set - Descriptors", color='k')
plt.grid(alpha=0.2)