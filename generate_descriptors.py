import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import rdkit.Chem.rdMolDescriptors as rdMolDescriptors
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

def get_comprehensive_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    desc_2d = Descriptors.CalcMolDescriptors(mol)
    feat_2d = list(desc_2d.values())

    mol_3d = Chem.AddHs(mol)
    
    res = AllChem.EmbedMolecule(mol_3d, randomSeed=42, enforceChirality=True)
    if res != 0:
        res = AllChem.EmbedMolecule(mol_3d, randomSeed=42, useRandomCoords=True)
        
    if res == 0:
        try:
            AllChem.MMFFOptimizeMolecule(mol_3d)
        except:
            pass
            
        feat_3d = [
            rdMolDescriptors.CalcRadiusOfGyration(mol_3d),
            rdMolDescriptors.CalcAsphericity(mol_3d),
            rdMolDescriptors.CalcEccentricity(mol_3d),
            rdMolDescriptors.CalcInertialShapeFactor(mol_3d),
            rdMolDescriptors.CalcNPR1(mol_3d),
            rdMolDescriptors.CalcNPR2(mol_3d),
            rdMolDescriptors.CalcPMI1(mol_3d),
            rdMolDescriptors.CalcPMI2(mol_3d),
            rdMolDescriptors.CalcPMI3(mol_3d)
        ]
        
        autocorr_3d = list(rdMolDescriptors.CalcAUTOCORR3D(mol_3d))
        feat_3d.extend(autocorr_3d)
        
    else:
        feat_3d = [0.0] * (9 + 80)

    combined_features = feat_2d + feat_3d
    combined_features = np.nan_to_num(combined_features, nan=0.0, posinf=0.0, neginf=0.0).tolist()
    
    return combined_features

def main():
    dataset_csv_path = "lipophilicity/raw/lipophilicity.txt"
    output_txt_path = "lipophilicity_3d_rdkit_features.txt"

    df = pd.read_csv(dataset_csv_path)
    
    if 'smiles' in df.columns:
        smiles_list = df['smiles'].tolist()
    elif 'smi' in df.columns:
        smiles_list = df['smi'].tolist()
    else:
        smiles_list = df.iloc[:, 0].tolist()
        
    feature_length = 0
    for smi in smiles_list:
        sample_feat = get_comprehensive_features(smi)
        if sample_feat is not None:
            feature_length = len(sample_feat)
            break
            
    with open(output_txt_path, 'w') as f:
        f.write("node_id\tfeatures\n")
        
        for i, smi in enumerate(tqdm(smiles_list)):
            features = get_comprehensive_features(smi)
            
            if features is None or len(features) != feature_length:
                features = [0.0] * feature_length
                
            feat_str = ",".join([f"{val:.6f}" for val in features])
            f.write(f"{i}\t{feat_str}\n")
            
if __name__ == "__main__":
    main()