from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs,collect_data_files,copy_metadata
import sys

project=Path(SPECPATH).parent
data=[(str(project/file),".") for file in ("pose.task","sample.webm","HANDBOOK.html","SPORT_SOURCES.md")]
for name in ("motionlab/studio","motionlab/sport","benchmarks"):
    data.extend((str(file),name) for file in (project/name).iterdir() if file.suffix in {".svg",".html",".json",".jpg",".ttf",".txt"})
data.extend(collect_data_files("mediapipe"))
data.extend(copy_metadata("mediapipe"))
libs=collect_dynamic_libs("mediapipe")+collect_dynamic_libs("mujoco",search_patterns=["*.so","*.so.*","*.dll"])
hidden=["av._bundle","motionlab.paired_capture","motionlab.example","motionlab.studio.wizard","motionlab.studio.results","mediapipe.tasks.python.vision.pose_landmarker","scipy.special._ufuncs_cxx"]
a=Analysis([str(project/"packaging/entry.py")],pathex=[str(project)], binaries=libs,datas=data,hiddenimports=hidden,
    excludes=["IPython","notebook","pytest","tkinter","PySide6.QtWebEngineWidgets","PySide6.QtWebEngineCore","PySide6.QtPdf","PySide6.QtQml","PySide6.QtQuick","PySide6.QtDesigner","ezc3d","mujoco_studio_wasm"],
    hooksconfig={"matplotlib":{"backends":["Agg"]}},noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name="MotionLab",debug=False,strip=False,upx=False,console=sys.platform!="win32")
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name="MotionLab")
