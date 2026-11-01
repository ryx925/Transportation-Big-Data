"""Use the bundled MIT author modules without installing the full image-processing stack."""
from pathlib import Path
import sys
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'osm_highway_paper_mpl_cache'))
VENDOR=Path(__file__).resolve().parent/'vendor'
if str(VENDOR) not in sys.path: sys.path.insert(0,str(VENDOR))
