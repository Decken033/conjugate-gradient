"""Restore the supplied thermal2 matrix from its bundled gzip archive."""
import gzip
import hashlib
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MATRIX_SHA256 = 'f22cafc97c150c1333545f519ee92226f8407ec281938a6a39b5ff685d61acf2'
MATRIX_BYTES = 163044976


def digest_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_matrix(root=None):
    root = Path(root) if root is not None else ROOT
    matrix = root / 'data/thermal2/thermal2.mtx'
    archive = matrix.with_suffix('.mtx.gz')
    if matrix.exists():
        if matrix.stat().st_size != MATRIX_BYTES or digest_file(matrix) != MATRIX_SHA256:
            raise ValueError('Existing thermal2 matrix differs from the supplied input; it was not overwritten: ' + str(matrix))
        return matrix
    if not archive.is_file():
        raise FileNotFoundError('Missing bundled matrix archive: ' + str(archive))

    temporary = None
    try:
        digest = hashlib.sha256()
        total = 0
        with tempfile.NamedTemporaryFile(mode='wb', prefix='.thermal2-', suffix='.tmp', dir=str(matrix.parent), delete=False) as output:
            temporary = Path(output.name)
            with gzip.open(archive, 'rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    total += len(block)
                    if total > MATRIX_BYTES:
                        raise ValueError('Bundled matrix exceeds the expected uncompressed size')
                    digest.update(block)
                    output.write(block)
        if total != MATRIX_BYTES or digest.hexdigest() != MATRIX_SHA256:
            raise ValueError('Bundled matrix does not match the original input SHA-256')
        if matrix.exists():
            if matrix.stat().st_size != MATRIX_BYTES or digest_file(matrix) != MATRIX_SHA256:
                raise ValueError('A different matrix appeared during restoration; it was not overwritten')
        else:
            os.replace(str(temporary), str(matrix))
        return matrix
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        print('PASS: original thermal2 matrix available at ' + str(prepare_matrix()))
    except (OSError, ValueError, EOFError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        sys.exit(1)
