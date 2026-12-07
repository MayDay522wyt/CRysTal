"""Create an additive, content-verified snapshot; never mutate experiment sources."""
from pathlib import Path
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile

PROJECT=Path('/export/home/wuyueting/Interpretability/CRysTal_v1')
ACCOUNT=Path('/export/home/wuyueting')
EXPERIMENT=PROJECT/'revision_experiment/Derm7pt_Official_Refit_20261109'
RANK=PROJECT/'revision_experiment/Derm7pt_Rank_Rare_20261109'
SEARCH=PROJECT/'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106'
PREFIX=ACCOUNT/'miniconda3/envs/mae-wyt'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def command(args):
    r=subprocess.run(args,capture_output=True,text=True,check=True,cwd=PROJECT)
    return r.stdout


def main():
    created=datetime.now(timezone.utc)
    tag='Derm7pt_Official_Refit_20261109_v1_'+created.strftime('%Y%m%dT%H%M%SZ')
    dest=PROJECT/'revision_archive'/tag
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'metadata').mkdir()
    files=set()
    def add(path):
        path=Path(path).absolute()
        if not path.is_file():raise FileNotFoundError(path)
        path.relative_to(ACCOUNT)
        files.add(path)
    def tree(path):
        for f in Path(path).rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':add(f)
    focal=[EXPERIMENT,PROJECT/'revision_audit_20261109/derm7pt_official_mapping_rescore',
           PROJECT/'revision_audit_20261109/derm7pt_feature_tendency_explanation']
    for directory in focal:tree(directory)
    # Capture every current fitted parameter, selection, prediction, audit, and lock.
    assert json.loads((EXPERIMENT/'verification.json').read_text())['status']=='PASS'
    verified_source_entries=0
    def checked_lock(path):
        nonlocal verified_source_entries
        mapping=json.loads(Path(path).read_text())
        add(path)
        for name,digest in mapping.items():
            assert sha(name)==digest,('Source lock mismatch',name)
            add(name);verified_source_entries+=1
    for lockfile in [EXPERIMENT/'input_lock.json',EXPERIMENT/'all_tuning_lock.json',
                     EXPERIMENT/'numerical_refinement_lock.json',EXPERIMENT/'delivery_sha256.json',
                     SEARCH/'input_lock.json',*EXPERIMENT.glob('fitting/*/tuning_lock.json')]:
        checked_lock(lockfile)
    # Complete the small import dependencies without copying unrelated fitted studies.
    code_dirs=[RANK,PROJECT/'revision_experiment/Alpha_Constraints_ReLU_20261109',
               PROJECT/'revision_experiment/Joint4_Derm7pt_Breast_v1',SEARCH,
               PROJECT/'revision_experiment/X6_20261106',PROJECT/'revision_experiment/X6_Derm7pt_20261106_v2']
    for folder in code_dirs:
        for pattern in ['*.py','plan.json','protocol.json']:
            for f in folder.glob(pattern):add(f)
    tree(RANK/'results')
    if (RANK/'inputs').is_dir():tree(RANK/'inputs')
    for i in range(10):add(SEARCH/f'fitting/repeat_{i}/draw.csv')
    raw=ACCOUNT/'skin_data/Derm7pt'
    for name in ['meta/meta.csv','derm7pt_v2_onehot.7cat.csv','derm7pt_v2_bm_feature.json',
                 'data_process.ipynb','derm7pt_v2_7cat_clean_report.json']:
        add(raw/name)
    add(PREFIX/'lib/python3.9/site-packages/timm/models/vision_transformer.py')
    add(Path(__file__))
    # Package records contain versions/builds, without environment variables or credentials.
    environment=dict(created_UTC=created.isoformat(),python_executable=sys.executable,
        python_version=sys.version,platform=platform.platform(),
        pip_packages=json.loads(command([str(PREFIX/'bin/python'),'-m','pip','list','--format=json'])))
    conda=json.loads(command([str(ACCOUNT/'miniconda3/bin/conda'),'list','-p',str(PREFIX),'--json']))
    environment['conda_packages']=[{k:r.get(k) for k in ['name','version','build_string','platform']} for r in conda]
    environment['gpu_inventory']=command(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total','--format=csv,noheader'])
    environment['git_root']=command(['git','rev-parse','--show-toplevel']).strip()
    environment['git_HEAD']=command(['git','rev-parse','HEAD']).strip()
    environment['version_identity']='Exact per-file hashes define this snapshot; no commit was made to the encompassing home repository.'
    dump(dest/'metadata/environment.json',environment)
    print('SOURCE LOCKS PASS; COPYING',len(files),'FILES',flush=True)
    inventory=[]
    for source in sorted(files):
        relative=Path('payload')/source.relative_to(ACCOUNT)
        target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        digest=sha(target)
        assert sha(source)==digest,('Source changed while copying',str(source))
        inventory.append(dict(original_path=str(source),snapshot_path=relative.as_posix(),
            bytes=target.stat().st_size,sha256=digest))
    dump(dest/'metadata/file_inventory.json',inventory)
    with (dest/'metadata/file_inventory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['original_path','snapshot_path','bytes','sha256'])
        writer.writeheader();writer.writerows(inventory)
    readme='''CRysTal / Derm7pt RN50 官方标签统一重拟合：保留快照

主实验目录：revision_experiment/Derm7pt_Official_Refit_20261109
结果入口：results/Derm7pt_官方标签统一重拟合.xlsx
范围：完整23概念、7类别、固定lambda=0.001，原413/203/395划分；10次配对重采样，另保存全训练池拟合。
标签规则：在派生副本中将within regression按照作者代码归为regular vessels；训练12例、调参14例、测试20例统一转换。

保存内容：所有当前拟合权重和候选参数、训练抽样及折分、配置与锁文件、逐病例预测、全部汇总和置信区间、收敛诊断、独立核验；两次前置标签审计；依赖代码、原输入清单、冻结激活/LRP/logits、诊断权重，以及mae-wyt包版本。
原CRysTal与排序辅助方案分别保留，没有挑选种子或只保存有利结果。
原CRysTal相对固定lambda LE的四项均值均较高；辅助方案继续提高feature/tendency，但MCC、F1和响应重建存在代价。结果仍属探索性，不能解释成普遍优于独立调参LE。

复现边界：包含本轮映射拟合与评估所用的冻结缓存；没有打包原始皮肤镜图像或整个Conda环境。重新提取图像特征需另行准备原图与相应运行环境。
payload按/export/home/wuyueting/下的相对路径保存；代码仍保留原绝对路径。恢复到其他账户或位置时需明确映射这些路径，不能直接在归档中原地重跑。
复核入口（恢复副本/原环境）：python revision_experiment/Derm7pt_Official_Refit_20261109/verify.py
重新拟合时使用新版本目录，不覆盖本快照；resume_refined.py包含同一目标的收敛精修入口。

完整性：metadata/file_inventory.json逐文件记录原路径、快照路径、大小和SHA-256。ARCHIVE_SHA256.txt记录压缩包校验值，archive_verification.json记录逐成员验证。
本快照与工作目录位于同一服务器存储，不代表异地备份。原始数据、工作代码和历史结果未作修改。
'''
    (dest/'README.txt').write_text(readme)
    assert all(sha(dest/r['snapshot_path'])==r['sha256'] for r in inventory)
    manifest=dict(snapshot_id=tag,created_UTC=created.isoformat(),state='sources_copied_and_verified',
        project=str(PROJECT),experiment=str(EXPERIMENT),files=len(inventory),
        payload_bytes=sum(r['bytes'] for r in inventory),verified_source_lock_entries=verified_source_entries,
        includes_frozen_inputs_and_diagnostic_weights=True,includes_original_images=False,
        modifies_original_files=False,source_experiment_verification='PASS',
        entry_workbook='payload/Interpretability/CRysTal_v1/revision_experiment/Derm7pt_Official_Refit_20261109/results/Derm7pt_官方标签统一重拟合.xlsx')
    dump(dest/'snapshot.json',manifest)
    print('COPY VERIFIED; CREATING ARCHIVE',manifest['payload_bytes'],flush=True)
    archive=dest/(tag+'.tar.gz')
    members=[dest/'README.txt',dest/'snapshot.json',*sorted((dest/'metadata').glob('*')),
             *[dest/r['snapshot_path'] for r in inventory]]
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for f in members:tar.add(f,arcname=f.relative_to(dest).as_posix(),recursive=False)
    expected={f.relative_to(dest).as_posix():sha(f) for f in members}
    with tarfile.open(archive,'r:gz') as tar:
        seen=set()
        for member in tar:
            assert member.isfile() and member.name in expected and member.name not in seen
            h=hashlib.sha256()
            with tar.extractfile(member) as stream:
                for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
            assert h.hexdigest()==expected[member.name],member.name
            seen.add(member.name)
        assert seen==set(expected)
    digest=sha(archive)
    (dest/'ARCHIVE_SHA256.txt').write_text(digest+'  '+archive.name+'\n')
    report=dict(status='PASS',snapshot_id=tag,archive=str(archive),archive_bytes=archive.stat().st_size,
        archive_sha256=digest,verified_archive_members=len(seen),payload_files=len(inventory),
        all_payload_hashes_match_sources=True,all_tar_members_verified=True,
        original_experiment_and_raw_data_unchanged=True)
    dump(dest/'archive_verification.json',report)
    # Only the new snapshot is marked read-only; leave all working files untouched.
    for f in dest.rglob('*'):
        if f.is_file():f.chmod(0o444)
    for folder in sorted([f for f in dest.rglob('*') if f.is_dir()],key=lambda p:len(p.parts),reverse=True):
        folder.chmod(0o555)
    dest.chmod(0o555)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
