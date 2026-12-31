"""Build the checkout (including example inputs) or the 14B checkpoint archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
NOTICES = {'LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md'}
TOP = NOTICES | {'.gitignore', 'README.md', 'README.zh-CN.md',
       'assets/teaser.png', 'assets/pipeline.png', 'run_example.sh', 'environment.yml',
       'requirements.txt', 'requirements-preprocess.txt'}
DIRS = {'accelerators', 'configs', 'demo', 'examples', 'runtime', 'scripts', 'tests', 'ttt_scene'}
SUFFIXES = {'.py', '.js', '.css', '.html', '.woff2', '.svg', '.txt', '.yaml', '.json'}
MODEL = Path('checkpoints/14B')
METADATA = {MODEL / name for name in ('identity.json', 'architecture.json', 'model_card.json')}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def files(component):
    if component == 'weights':
        return sorted(METADATA.union(map(Path, NOTICES), {MODEL / 'model.safetensors'}))
    listing = subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard', '-z'], cwd=ROOT)
    paths = {Path(name) for name in listing.decode().split('\0') if name}
    missing = METADATA.union(map(Path, TOP)) - paths
    if missing:
        raise ValueError(f'Missing release files: {missing}')
    for rel in paths:
        if str(rel) in TOP or rel in METADATA:
            continue
        if rel.match('examples/r*/warp.mkv') and len(rel.parts) == 3:
            continue
        if rel.match('examples/routes/*/[ABC].mkv') and len(rel.parts) == 4:
            continue
        base = rel.parts[0]
        if rel.parent.parent == Path('examples/edits') and rel.name in {'patches.zip', 'warp.mkv', 'warp-00.mkv', 'warp-01.mkv'}:
            continue
        legal = rel.parts[:2] in {('provenance', 'legal'), ('third_party', 'licenses')}
        allowed = {'.mp4', '.png', '.txt', '.json', '.npz', '.yaml'} if base == 'examples' else SUFFIXES
        if ((base not in DIRS and not legal) or rel.suffix not in allowed or
                set(rel.parts) & {'tmp', 'cache', 'outputs', 'temp', '__pycache__', '.git'}):
            raise ValueError(f'Unexpected release file: {rel}')
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', choices=['code', 'weights'], default='code')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--manifest-only', action='store_true')
    args = parser.parse_args()
    code = args.component == 'code'
    dest = args.output or ROOT / 'release' / ('TTT-scene-code.tar.gz' if code else 'TTT-scene-14B.tar')
    dest.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    identity = json.loads((ROOT / MODEL / 'identity.json').read_text())
    for rel in files(args.component):
        path = ROOT / rel
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f'Expected a regular file without symlinks: {rel}')
        size = path.stat().st_size
        if code and size >= 100_000_000:
            raise ValueError(f'File too large for checkout: {rel}')
        digest = sha(path)
        if rel.suffix == '.safetensors' and digest != identity['sha256']:
            raise ValueError('14B checkpoint checksum mismatch')
        entries.append(dict(path=str(rel), bytes=size, sha256=digest))
    with TemporaryDirectory(dir=dest.parent) as work:
        archive = Path(work) / dest.name
        if not args.manifest_only:
            with tarfile.open(archive, 'w:gz' if code else 'w') as tar:
                for item in entries:
                    tar.add(ROOT / item['path'], arcname='TTT-scene/' + item['path'], recursive=False)
        report = dict(component=args.component, bytes=sum(i['bytes'] for i in entries),
                      archive=None if args.manifest_only else dest.name,
                      archive_sha256=None if args.manifest_only else sha(archive))
        manifest = dest.with_name(dest.name + '.manifest.json')
        pending = Path(work) / manifest.name
        pending.write_text(json.dumps(dict(report, files=entries), indent=2))
        if not args.manifest_only:
            archive.replace(dest)
        pending.replace(manifest)
        print(dict(report, files=len(entries)))


if __name__ == '__main__':
    main()
