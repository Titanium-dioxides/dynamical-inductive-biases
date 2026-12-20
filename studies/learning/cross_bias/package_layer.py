"""Build a portable package. No model data or prior experiment directory needed."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

root=Path(__file__).resolve().parent
with ZipFile(root/'compact_encoder.zip','w',compression=ZIP_DEFLATED) as z:
    for name in ['__init__.py','layer.py','packed.py','rule.py','USAGE.md']:
        z.write(root/name,'compact_encoder/'+name)
with ZipFile(root/'compact_encoder.zip') as z:
    assert z.testzip() is None
