"""Audit the exact Git-tracked release: code, configuration and documentation only."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    '.gitignore', 'LICENSE', 'README.md', 'pyproject.toml',
    '.github/workflows/check.yml', 'scripts/check_public.py',
    'tests/test_workflow.py', 'tests/test_model.py',
    *('src/oct_choroid/' + name + '.py' for name in (
        '__init__', '__main__', 'annotations', 'cli', 'fovea', 'imaging',
        'inference', 'measurement', 'model', 'training')),
}


def main():
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    tracked = {name for name in tracked if name}
    if tracked != ALLOWED:
        raise SystemExit(f'Unexpected or missing tracked paths: {tracked ^ ALLOWED}')
    for name in sorted(tracked):
        path = ROOT / name
        if path.is_symlink():
            raise SystemExit(f'Symbolic link is not allowed: {name}')
        content = path.read_text(encoding='utf-8')
        if not name.isascii() or re.search(r'[\u3400-\u9fff]', content):
            raise SystemExit(f'Only English filenames and release text are allowed: {name}')
        if len(content) > 100_000:
            raise SystemExit(f'Unexpected file size: {name}')
        if re.search(r'(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\b[A-Za-z]:[\\/])', content):
            raise SystemExit(f'Credential or local absolute path found: {name}')
    print(f'Public audit passed: {len(tracked)} text-only files; no data or weights tracked.')


if __name__ == '__main__':
    main()
