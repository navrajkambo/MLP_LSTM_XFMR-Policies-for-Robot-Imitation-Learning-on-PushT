"""One-time baseline export and verified archive of superseded PushT records."""
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'src/pusht_keypoints_run'
DOC = ROOT / 'doc'
DEST = DOC / 'baselines'
ARCHIVE = DOC / 'archive/legacy_runs.zip'


def checked(path):
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT) or resolved == ROOT or '.git' in resolved.parts:
        raise RuntimeError(f'Unsafe cleanup target: {resolved}')
    return resolved


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if ARCHIVE.exists():
        raise RuntimeError('Archive exists: inspect it before repeating this one-time cleanup.')
    DEST.mkdir(parents=True, exist_ok=True)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    cv = RUN / 'cross_validation/80c5a0bb76802dbd'
    pilot = RUN / 'repair_pilot'
    sim = RUN / 'simulator_evaluation'
    local = RUN / 'local_repair_run'
    copies = {
        cv / 'all_runs.csv': 'cv_all_runs.csv',
        cv / 'summary.csv': 'cv_model_summary.csv',
        cv / 'fold_means_by_seed.csv': 'cv_seed_means.csv',
        cv / 'experiment.json': 'cv_experiment.json',
        RUN / 'test_fold0_seed42_k4_H1_drop0.1.csv': 'single_run_test.csv',
        sim / '5531bf724e145f54/episodes.csv': 'simulator_original_50_episodes.csv',
        sim / '9c02c6adbfd8730b/model_summary.csv': 'simulator_original_50_summary.csv',
        sim / '9c02c6adbfd8730b/per_checkpoint_summary.csv': 'simulator_original_50_checkpoints.csv',
        sim / '9c02c6adbfd8730b/protocol.json': 'simulator_original_50_protocol.json',
        pilot / 'development_comparison.csv': 'relative_h8_development_comparison.csv',
        pilot / 'expert_final_coverage_audit.csv': 'expert_final_coverage.csv',
        pilot / 'confirmation/summary.csv': 'relative_h8_confirmation_summary.csv',
        pilot / 'confirmation/episodes.csv': 'relative_h8_confirmation_episodes.csv',
        pilot / 'confirmation/protocol.json': 'relative_h8_confirmation_protocol.json',
        pilot / 'LSTM_h8_history.csv': 'relative_h8_plain_training_history.csv',
        pilot / 'LSTM_relative_h8_history.csv': 'relative_h8_training_history.csv',
        sim / '9d21ee725472dabb/episodes.csv': 'gmm_development_10_episodes.csv',
        sim / '9d21ee725472dabb/per_checkpoint_summary.csv': 'gmm_development_10_summary.csv',
        sim / '9d21ee725472dabb/protocol.json': 'gmm_development_10_protocol.json',
        local / 'live_verification.json': 'gmm_development_live_verification.json',
    }
    mapping = {}
    exported = []
    for source, name in copies.items():
        target = checked(DEST / name)
        shutil.copyfile(checked(source), target)
        assert sha(source) == sha(target)
        mapping['../' + source.relative_to(ROOT).as_posix()] = 'baselines/' + name
        exported.append({'source': source.relative_to(ROOT).as_posix(),
                         'destination': target.relative_to(ROOT).as_posix(), 'sha256': sha(target)})
    for seed in (20000, 20001):
        source = local / f'episode_{seed}.gif'
        target = DOC / f'assets/pusht_development_{seed}.gif'
        shutil.copyfile(checked(source), checked(target))
        assert sha(source) == sha(target)
        mapping['../' + source.relative_to(ROOT).as_posix()] = target.relative_to(DOC).as_posix()
    for name in ('PushT_Repair_Local_Executed.ipynb', 'run.log'):
        mapping['../src/pusht_keypoints_run/local_repair_run/' + name] = 'archive/legacy_runs.zip'

    folders = [RUN / 'cross_validation', sim / '9c02c6adbfd8730b', sim / '5531bf724e145f54',
               sim / '9d21ee725472dabb', local, RUN / 'paired_lstm_comparison']
    files = {p for folder in folders for p in folder.rglob('*') if p.is_file()}
    files.update(p for p in pilot.rglob('*') if p.is_file() and p.suffix != '.pt')
    audit = ROOT / 'src/pusht_expert_replay_audit/0dd21913eeb7b3bb'
    files.update(audit.glob('episode_*_steps.csv'))
    files.update(audit.glob('episode_*_summary.json'))
    files.add(RUN / 'paired_lstm_comparison.log')
    files = sorted(checked(p) for p in files)
    records = [{'path': p.relative_to(ROOT).as_posix(), 'size': p.stat().st_size, 'sha256': sha(p)} for p in files]
    temporary = ARCHIVE.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for p, record in zip(files, records):
            archive.write(p, record['path'])
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        for record in records:
            assert hashlib.sha256(archive.read(record['path'])).hexdigest() == record['sha256']
    temporary.replace(ARCHIVE)
    # Verify current contents again before removing any working copy.
    for p, record in zip(files, records):
        assert sha(p) == record['sha256'], f'Changed during cleanup: {p}'
    for p in files:
        checked(p).unlink()
    parents = {parent for p in files for parent in p.parents if parent.is_relative_to(ROOT / 'src')}
    for parent in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        if parent.is_dir() and not any(parent.iterdir()):
            checked(parent).rmdir()
    for p in (ROOT / 'src/__pycache__').glob('*.pyc'):
        checked(p).unlink()
    cache = ROOT / 'src/__pycache__'
    if cache.is_dir() and not any(cache.iterdir()):
        checked(cache).rmdir()
    manifest = {'archive': ARCHIVE.relative_to(ROOT).as_posix(), 'archive_sha256': sha(ARCHIVE),
                'archived_file_count': len(records), 'uncompressed_bytes': sum(r['size'] for r in records),
                'archive_bytes': ARCHIVE.stat().st_size, 'exported_files': exported, 'archived_files': records}
    (DOC / 'archive/cleanup_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for p in DOC.glob('*.md'):
        text = p.read_text(encoding='utf-8')
        for old, new in mapping.items():
            text = text.replace(old, new)
        p.write_text(text, encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ['archived_file_count', 'uncompressed_bytes', 'archive_bytes']}, indent=2))
    print('Export and archive SHA-256 hashes verified before removing superseded working copies.')


if __name__ == '__main__':
    main()
