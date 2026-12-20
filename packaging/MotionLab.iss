[Setup]
AppName=MotionLab
AppVersion=1.1.0
DefaultDirName={localappdata}\Programs\MotionLab
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
OutputDir=..\dist
OutputBaseFilename=MotionLab-Setup
Compression=lzma2
[Files]
Source: "..\build\portable\MotionLab\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
[Icons]
Name: "{autoprograms}\MotionLab"; Filename: "{app}\MotionLab.exe"
Name: "{autoprograms}\MotionLab Lab"; Filename: "{app}\MotionLab.exe"; Parameters: "--lab"
Name: "{autodesktop}\MotionLab"; Filename: "{app}\MotionLab.exe"
