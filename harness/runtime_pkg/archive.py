"""Archive study configuration/source/log/raw files with per-member hashes."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from prepare_remote import S, dump, sha


def _digest_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def archive(study_root=S, destination=None):
    study = Path(study_root)
    destination = Path(destination) if destination else study / 'ARCHIVE.tar.gz'
    excluded = {'ARCHIVE.tar.gz', 'ARCHIVE_MANIFEST.json', 'ARCHIVE_RECEIPT.json'}
    files = [path for path in sorted(study.rglob('*')) if path.is_file()
             and not path.is_symlink() and path.name not in excluded
             and not (path.suffix == '.gz' and path.name.startswith('ARCHIVE'))]
    manifest = {'schema': 'ours1-archive-members/v1', 'root': str(study),
                'members': {str(path.relative_to(study)): {
                    'sha256': sha(path), 'bytes': path.stat().st_size} for path in files}}
    manifest_path = study / 'ARCHIVE_MANIFEST.json'
    dump(manifest_path, manifest)
    with tarfile.open(destination, 'w:gz') as tar:
        for path in files + [manifest_path]:
            tar.add(path, arcname=str(path.relative_to(study)), recursive=False)
    actual = {}
    with tarfile.open(destination, 'r:gz') as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            stream = tar.extractfile(member)
            actual[member.name] = {'sha256': _digest_stream(stream), 'bytes': member.size}
    expected = {**manifest['members'], 'ARCHIVE_MANIFEST.json': {
        'sha256': sha(manifest_path), 'bytes': manifest_path.stat().st_size}}
    if actual != expected:
        raise RuntimeError('Archive member hash verification failed')
    receipt = {'gate': 'PASS', 'archive': str(destination),
               'archive_sha256': sha(destination), 'archive_bytes': destination.stat().st_size,
               'members': actual, 'member_count': len(actual),
               'all_config_source_log_and_raw_files_included': True}
    dump(study / 'ARCHIVE_RECEIPT.json', receipt)
    return receipt


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else S
    print(json.dumps(archive(root), indent=2))
