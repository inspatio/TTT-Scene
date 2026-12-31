#!/usr/bin/env python3
"""Rebuild the editable recovered frontend without a Node dependency."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'demo/frontend_src'
target=ROOT/'demo/app/frontend/dist'
for name,dest in [('app.js','assets/index-voiceover-scenes-free-view.js'),('style.css','assets/index-CRRUi2js.css'),('index.html','index.html')]:
    (target/dest).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source/name,target/dest)
shutil.copytree(source/'fonts',target/'assets/fonts',dirs_exist_ok=True)
shutil.copyfile(source/'favicon.svg',target/'favicon.svg')
shutil.copyfile(source/'scene-end.js',target/'assets/scene-end.js')
print('Frontend rebuilt from demo/frontend_src')
