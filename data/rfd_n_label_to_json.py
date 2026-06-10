import argparse
import json
import glob
import os
import re
import math
import numpy as np
import warnings
from Bio.PDB import PDBParser, Superimposer, PPBuilder
from Bio import BiopythonWarning

# 불필요한 PDB 파싱 경고 숨기기
warnings.simplefilter('ignore', BiopythonWarning)

def parse_pdb_coords(pdb_path):
    """
    1. RFdiffusion PDB에서 N, CA, C, O 백본 좌표를 추출
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("tmp", pdb_path)
    
    model = structure[0]
    chain = list(model)[0]
    coords = []
    
    for residue in chain:
        if residue.id[0] == ' ': # 물분자 등 이종원자 제외
            try:
                n = residue['N'].get_coord().tolist()
                ca = residue['CA'].get_coord().tolist()
                c = residue['C'].get_coord().tolist()
                o = residue['O'].get_coord().tolist()
                coords.append([n, ca, c, o])
            except KeyError:
                return None
    return coords


def calc_plddt(log_path, base_name, plddt_threshold=95.0):
    """
    2. log.txt를 파싱하여 pLDDT >= threshold 비율과 표준편차를 계산
    """
    if not os.path.exists(log_path):
        return 0.0, 0.0

    plddt_list = []
    current_query_match = False

    with open(log_path, 'r') as f:
        for line in f:
            # Query 라인에서 현재 타겟 백본 이름이 있는지 확인
            if "Query" in line:
                if base_name in line:
                    current_query_match = True
                else:
                    current_query_match = False

            # 타겟 백본의 예측 결과 중 'rank_001' (최고 모델)의 pLDDT 추출
            elif current_query_match and "rank_001" in line and "pLDDT=" in line:
                match = re.search(r'pLDDT=([\d\.]+)', line)
                if match:
                    plddt_list.append(float(match.group(1)))
                    current_query_match = False # 중복 방지

    if not plddt_list:
        return 0.0, 0.0

    plddt_array = np.array(plddt_list)
    success_ratio = np.mean(plddt_array >= plddt_threshold)
    std_dev = np.std(plddt_array)

    return float(success_ratio), float(std_dev)


def calc_rmsd(rfd_pdb_path, af2_pdb_paths, rmsd_threshold=2.0):
    """
    3. RFD 백본과 여러 AF2 백본 간의 RMSD를 계산하여 RMSD <= threshold 비율과 표준편차 계산
    """
    if not af2_pdb_paths:
        return 0.0, 0.0

    parser = PDBParser(QUIET=True)
    rfd_structure = parser.get_structure("rfd", rfd_pdb_path)

    # RFD 모델 백본 원자 리스트화
    rfd_atoms = [atom for atom in rfd_structure.get_atoms() if atom.name in ['N', 'CA', 'C', 'O']]

    rmsd_list = []
    sup = Superimposer()

    for af2_path in af2_pdb_paths:
        af2_structure = parser.get_structure("af2", af2_path)
        af2_atoms = [atom for atom in af2_structure.get_atoms() if atom.name in ['N', 'CA', 'C', 'O']]

        # 길이가 같을 때만 비교 수행
        if len(rfd_atoms) == len(af2_atoms) and len(rfd_atoms) > 0:
            sup.set(rfd_atoms, af2_atoms)
            rmsd_list.append(sup.rms)

    if not rmsd_list:
        return 0.0, 0.0

    rmsd_array = np.array(rmsd_list)
    success_ratio = np.mean(rmsd_array <= rmsd_threshold)
    std_dev = np.std(rmsd_array)

    return float(success_ratio), float(std_dev)


def calc_ramachandran(af2_pdb_paths):
    """
    4. AF2 구조들의 라마찬드란 각도(Phi/Psi)를 구하여, Favored region 비율의 대푯값 계산
    """
    if not af2_pdb_paths:
        return 0.0
        
    parser = PDBParser(QUIET=True)
    ppb = PPBuilder()
    
    favored_ratios = []
    
    for af2_path in af2_pdb_paths:
        structure = parser.get_structure("af2", af2_path)
        valid_angles = 0
        favored_angles = 0
        
        for pp in ppb.build_peptides(structure):
            for phi, psi in pp.get_phi_psi_list():
                if phi is not None and psi is not None:
                    valid_angles += 1
                    phi_deg = math.degrees(phi)
                    psi_deg = math.degrees(psi)
                    
                    # 가장 기본적인 Favored Region (Alpha-helix & Beta-sheet 근사치)
                    # 실제 구현 시 더 엄격한 범위를 적용할 수 있습니다.
                    if (-180 <= phi_deg <= -40 and -80 <= psi_deg <= 50) or \
                       (-180 <= phi_deg <= -40 and (psi_deg >= 90 or psi_deg <= -150)) or \
                       (30 <= phi_deg <= 100 and -10 <= psi_deg <= 100):
                        favored_angles += 1
                        
        if valid_angles > 0:
            favored_ratios.append(favored_angles / valid_angles)
            
    if not favored_ratios:
        return 0.0
        
    # 모든 AF2 모델의 라마찬드란 Favored 비율의 평균을 대푯값으로 반환
    return float(np.mean(favored_ratios))


def main(args):
    all_structures = []
    
    # 지정한 디렉토리에서 대상 RFdiffusion PDB 탐색
    rfd_files = glob.glob(os.path.join(args.rfd_dir, "*.pdb"))
    log_path = os.path.join(args.af2_dir, "log.txt")
    
    for rfd_path in rfd_files:
        base_name = os.path.basename(rfd_path).replace(".pdb", "")

        # 1. 뼈대 좌표 추출
        coords = parse_pdb_coords(rfd_path)
        if not coords:
            continue

        # 2. 이 백본에서 파생된 AF2 PDB 파일들 검색 (예: C3_1_...mpnnID_007_rank_001.pdb)
        # base_name이 포함된 파일들을 가져옴
        af2_pdbs = glob.glob(os.path.join(args.af2_dir, f"*{base_name}*.pdb"))

        # 3. 각 지표 계산 함수 호출
        #    NOTE: Ramachandran 점수는 더 이상 label이 아니다. RFD 백본 자체에서
        #    feature_extraction(rama score)으로 모델 입력 feature로 들어가므로 제외한다.
        plddt_ratio, plddt_std = calc_plddt(log_path, base_name, args.plddt_threshold)
        rmsd_ratio, rmsd_std = calc_rmsd(rfd_path, af2_pdbs, args.rmsd_threshold)

        # 4. JSON Entry 조립
        entry = {
            "name": base_name,
            "seq": "X" * len(coords),
            "coords": coords,
            # 모델의 멀티헤드가 학습할 정답 배열 (Length: 4)
            # [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std]
            "labels": [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std]
        }
        all_structures.append(entry)
        print(f"[Processed] {base_name} | pLDDT(>={args.plddt_threshold:g}): {plddt_ratio:.2f} | "
              f"RMSD(<={args.rmsd_threshold:g}): {rmsd_ratio:.2f}")

    # 5. 최종 파일 저장
    with open(args.out_json, 'w') as f:
        json.dump(all_structures, f)
    print(f"\n[Completed] Total {len(all_structures)} structures with labels saved to {args.out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RFdiffusion Output & AF2 Labeling Pipeline")
    parser.add_argument('--rfd_dir', type=str, required=True, help="RFdiffusion 생성 PDB가 있는 폴더 경로")
    parser.add_argument('--af2_dir', type=str, required=True, help="AF2 검증 결과 (PDB들 및 log.txt)가 있는 폴더 경로")
    parser.add_argument('--out_json', type=str, default="rfd_labeled_dataset.json", help="저장할 최종 JSON 파일 경로")
    parser.add_argument('--plddt-threshold', dest='plddt_threshold', type=float, default=95.0,
                        help="pLDDT success threshold (>=), default=95.0")
    parser.add_argument('--rmsd-threshold', dest='rmsd_threshold', type=float, default=2.0,
                        help="scRMSD success threshold (<=) in Angstrom, default=2.0")

    args = parser.parse_args()
    main(args)