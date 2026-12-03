; GenAI Lab 설치 스크립트 틀 — 방식 A(docs/INSTALLER_DESIGN.md). scripts/build_installer.py가 @...@ 자리를 채워 컴파일한다.
; 작은 설치 파일(앱·실행기·문서)을 설치하고, 실행 환경(Python과 패키지)은 설치 중에 조각으로 받아 SHA-256을 대조한 뒤 푼다.
; 모델은 앱 첫 실행 때 '모델과 기본 그림체 받기'로 받는다(이 스크립트는 모델을 받지 않는다).
; 하지 않는 것: 관리자 권한 요청, 자동 시작 등록, 시스템 폴더 수정. 필요 Inno Setup 6.3 이상(x64compatible).

#define AppVersion "@VERSION@"
#define Staging "@STAGING@"

[Setup]
AppId={{34151E73-B4AA-4723-9182-5D0FE4FEA850}
AppName=GenAI Lab
AppVersion={#AppVersion}
AppVerName=GenAI Lab {#AppVersion}
DefaultDirName={localappdata}\Programs\GenAILab
DefaultGroupName=GenAI Lab
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1803 이상: 실행 환경을 푸는 tar.exe가 기본으로 있다
MinVersion=10.0.17134
OutputBaseFilename=GenAILab-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=GenAI Lab
SetupLogging=yes
; 앱 아이콘(남색 바탕·옆얼굴·코랄 붓자국, 16~256 7개 크기, 11/24 사용자 채택): 설치 파일·바로가기·프로그램 목록에 같은 것
SetupIconFile={#Staging}\GenAILab.ico
UninstallDisplayIcon={app}\GenAILab.ico

[Languages]
Name: "main"; MessagesFile: "@LANGUAGE_FILE@"

[Files]
Source: "{#Staging}\app\*"; DestDir: "{app}\app"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "{#Staging}\GenAILab.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\GenAILab.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\runtime-manifest.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\RELEASE_MANIFEST.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\TERMS.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Staging}\NOTICE.md"; DestDir: "{app}"; Flags: ignoreversion

[Tasks]
Name: "desktopicon"; Description: "바탕화면에 바로가기 만들기"

[Icons]
; 검은 창(콘솔)은 최소화로 띄운다(설계 7절 ④). 창이 뜰 때까지 10~20초 걸린다는 안내가 그 창에 나온다.
Name: "{autodesktop}\GenAI Lab"; Filename: "{app}\GenAILab.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\GenAILab.ico"; Flags: runminimized; Tasks: desktopicon
Name: "{autoprograms}\GenAI Lab"; Filename: "{app}\GenAILab.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\GenAILab.ico"; Flags: runminimized
; 설치 확인(다른 PC에서 기준 그림과 같은지, 설계 6절): 사용자 화면과 따로 연다
Name: "{autoprograms}\GenAI Lab 설치 확인"; Filename: "{app}\GenAILab.cmd"; Parameters: "--install-check"; WorkingDir: "{app}"; IconFilename: "{app}\GenAILab.ico"; Flags: runminimized

[Run]
Filename: "{app}\GenAILab.cmd"; WorkingDir: "{app}"; Description: "GenAI Lab 바로 실행"; Flags: postinstall nowait skipifsilent shellexec runminimized

[UninstallDelete]
; 설치 중에 푼 실행 환경과 앱이 실행 중에 만든 파일(기록·캐시)까지 지운다. 모델 폴더·설정은 아래 [Code]에서 물어본다.
Type: filesandordirs; Name: "{app}\runtime-main"
Type: filesandordirs; Name: "{app}\runtime-pose"
Type: filesandordirs; Name: "{app}\app"
; 설치 폴더는 실행 환경을 풀 때 [Code]가 먼저 만들어 Inno가 '만든 폴더'로 기록하지 않는다 → 비었으면 지운다(11/24 시험에서 빈 폴더가 남음)
Type: dirifempty; Name: "{app}"

[Code]
const
  NL = #13#10;                 { 줄바꿈. 줄 맨 앞에 '#'가 오면 전처리기가 지시문으로 읽어 컴파일이 멈춘다 }
  StopFreeGiB = @STOP_FREE_GIB@;
  WarnFreeGiB = @WARN_FREE_GIB@;
  MinGpuMiB = @MIN_GPU_MIB@;
  ZipName = '@ZIP_NAME@';
  ZipSha256 = '@ZIP_SHA256@';
  PartCount = @PART_COUNT@;
  DownloadGiB = '@DOWNLOAD_GIB@';
  { 설치 기록 자리. 괄호 안 값은 [Setup] AppId와 같아야 한다 }
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{34151E73-B4AA-4723-9182-5D0FE4FEA850}_is1';

var
  DownloadPage: TDownloadWizardPage;
  PartNames: TStringList;
  RuntimeAlreadyInstalled: Boolean;
  PreviousVersion: String;      { 이미 설치된 판. 처음 설치면 빈 문자열 }

{ 이미 설치된 판(같은 사용자의 설치 기록이 있고 그 폴더가 실제로 남아 있을 때). 없으면 빈 문자열.
  12/03: 업데이트인데도 화면이 처음 설치와 똑같아 '하나 더 설치하는 것'처럼 보였다 → 화면 문구를 나눈다. }
function InstalledVersion(): String;
var
  Folder: String;
begin
  Result := '';
  if RegQueryStringValue(HKEY_CURRENT_USER, UninstallKey, 'Inno Setup: App Path', Folder) and DirExists(Folder) then
    if not RegQueryStringValue(HKEY_CURRENT_USER, UninstallKey, 'DisplayVersion', Result) or (Result = '') then
      Result := '이전 판';
end;

{ 이미 설치된 것 위에 놓을 때 화면에 쓰는 낱말: 같은 판이면 '다시 설치', 다른 판이면 '업데이트'. }
function Action(): String;
begin
  if PreviousVersion = '{#AppVersion}' then
    Result := '다시 설치'
  else
    Result := '업데이트';
end;

{ 받은 조각이 이미 맞으면 다시 받지 않는다(다시 시도할 때 끊긴 조각만 받음). }
procedure AddRuntimePart(const Url, Name, Sha: String);
var
  Path: String;
begin
  PartNames.Add(Name);
  Path := ExpandConstant('{tmp}\') + Name;
  if FileExists(Path) and (CompareText(GetSHA256OfFile(Path), Sha) = 0) then
    exit;
  DownloadPage.Add(Url, Name, Sha);
end;

procedure QueueRuntimeParts;
begin
  DownloadPage.Clear;
  PartNames.Clear;
@RUNTIME_DOWNLOADS@
end;

{ NVIDIA 그래픽카드 메모리(MiB). 확인하지 못하면 -1. }
function GpuMemoryMiB(): Integer;
var
  ResultCode: Integer;
  OutFile: String;
  Lines: TArrayOfString;
begin
  Result := -1;
  OutFile := ExpandConstant('{tmp}\gpu-memory.txt');
  if Exec(ExpandConstant('{cmd}'), '/c nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits > "' + OutFile + '" 2>nul',
          '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0) then
    if LoadStringsFromFile(OutFile, Lines) and (GetArrayLength(Lines) > 0) then
      Result := StrToIntDef(Trim(Lines[0]), -1);
end;

{ 사양 안내는 막지 않고 알린다(설계 7절 ②). }
function InitializeSetup(): Boolean;
var
  Memory: Integer;
begin
  Result := True;
  Memory := GpuMemoryMiB();
  if Memory < 0 then
    Result := SuppressibleMsgBox('NVIDIA 그래픽카드를 확인하지 못했습니다(드라이버가 없거나 다른 회사 그래픽카드).' + NL +
      'GenAI Lab은 NVIDIA 그래픽카드(메모리 8GB 이상)가 있어야 그림을 만들 수 있습니다.' + NL + NL + '그래도 설치할까요?',
      mbConfirmation, MB_YESNO, IDYES) = IDYES
  else if Memory < MinGpuMiB then
    Result := SuppressibleMsgBox(Format('그래픽카드 메모리가 %d MB입니다. 8GB 미만이면 그림을 만들지 못하거나 매우 느릴 수 있습니다.', [Memory]) +
      NL + NL + '그래도 설치할까요?', mbConfirmation, MB_YESNO, IDYES) = IDYES;
  if not Result then
    exit;
  PreviousVersion := InstalledVersion();
  Log('이미 설치된 판: ' + PreviousVersion);
  { 같은 판을 실수로 한 번 더 설치하지 않게 먼저 묻는다(조용한 설치에서는 계속) }
  if PreviousVersion = '{#AppVersion}' then
    Result := SuppressibleMsgBox('GenAI Lab {#AppVersion} 판이 이미 설치돼 있습니다.' + NL +
      '다시 설치하면 같은 폴더의 앱 파일만 다시 놓습니다. 하나 더 설치되지 않고, 받은 모델·설정·만든 그림은 그대로입니다.' + NL +
      '앱이 제대로 열리지 않을 때만 다시 설치하면 됩니다.' + NL + NL + '다시 설치할까요?', mbConfirmation, MB_YESNO, IDYES) = IDYES;
end;

procedure InitializeWizard;
begin
  PartNames := TStringList.Create;
  DownloadPage := CreateDownloadPage('실행 환경 받기',
    '그림을 만드는 데 필요한 실행 환경(약 ' + DownloadGiB + 'GB)을 받습니다. 받은 파일은 SHA-256으로 확인합니다.', nil);
  if PreviousVersion = '{#AppVersion}' then
    WizardForm.Caption := 'GenAI Lab {#AppVersion} 다시 설치'
  else if PreviousVersion <> '' then
    WizardForm.Caption := 'GenAI Lab 업데이트 (' + PreviousVersion + ' → {#AppVersion})';
end;

{ 업데이트에서는 바로가기를 다시 묻지 않는다(지난번 고른 대로). }
function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := (PageID = wpSelectTasks) and (PreviousVersion <> '');
end;

{ 이미 같은 실행 환경이 설치돼 있으면(앱만 바뀐 판) 다시 받지 않는다. }
function InstalledRuntimeMatches(): Boolean;
var
  Content: AnsiString;
  Target: String;
begin
  Target := WizardDirValue;
  Result := FileExists(Target + '\runtime-main\python.exe') and FileExists(Target + '\runtime-pose\python.exe')
    and LoadStringFromFile(Target + '\runtime-manifest.json', Content) and (Pos(ZipSha256, String(Content)) > 0);
end;

{ 설치 준비 화면의 요약. 업데이트면 무엇이 바뀌고 무엇이 그대로인지를 맨 위에 적는다. }
function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  if PreviousVersion = '' then
  begin
    Result := MemoDirInfo;
    if MemoTasksInfo <> '' then
      Result := Result + NewLine + NewLine + MemoTasksInfo;
    exit;
  end;
  if PreviousVersion = '{#AppVersion}' then
    Result := 'GenAI Lab {#AppVersion} 판을 같은 자리에 다시 설치합니다.'
  else
    Result := '이미 설치된 GenAI Lab ' + PreviousVersion + ' 판을 {#AppVersion} 판으로 바꿉니다.';
  Result := Result + NewLine + '하나 더 설치하지 않습니다. 설치된 폴더는 그대로 하나입니다.' + NewLine + NewLine +
    '바뀌는 것:' + NewLine + Space + '앱 파일(같은 폴더에 덮어씀)' + NewLine;
  if not InstalledRuntimeMatches() then
    Result := Result + Space + '실행 환경(약 ' + DownloadGiB + 'GB를 다시 받음)' + NewLine;
  Result := Result + NewLine + '그대로 두는 것:' + NewLine;
  if InstalledRuntimeMatches() then
    Result := Result + Space + '실행 환경(다시 받지 않음)' + NewLine;
  Result := Result + Space + '받은 모델, 설정, 캐릭터 기억, 만든 그림' + NewLine + Space + '바로가기(지난번 고른 대로)' + NewLine + NewLine + MemoDirInfo;
  Log('준비 화면 요약: ' + Result);
end;

{ 업데이트·다시 설치일 때 화면 제목과 단추를 '설치' 대신 그 낱말로 바꾼다. }
procedure CurPageChanged(CurPageID: Integer);
begin
  if PreviousVersion = '' then
    exit;
  if CurPageID = wpReady then
  begin
    WizardForm.PageNameLabel.Caption := Action() + ' 준비 완료';
    WizardForm.PageDescriptionLabel.Caption := '이미 설치된 GenAI Lab을 바꿀 준비가 되었습니다. 새로 하나 더 설치하지 않습니다.';
    WizardForm.ReadyLabel.Caption := '아래 내용을 확인하고 [' + Action() + ']를 누르세요.';
    WizardForm.NextButton.Caption := Action();
  end
  else if CurPageID = wpInstalling then
  begin
    WizardForm.PageNameLabel.Caption := Action() + ' 중';
    WizardForm.PageDescriptionLabel.Caption := '앱 파일을 바꾸는 중입니다.';
  end
  else if CurPageID = wpFinished then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'GenAI Lab ' + Action() + ' 완료';
    WizardForm.FinishedLabel.Caption := 'GenAI Lab이 {#AppVersion} 판이 되었습니다. 받은 모델·설정·만든 그림은 그대로입니다.';
  end;
end;

{ 설치 폴더의 실행 환경으로 켜져 있는 앱(파이썬)이 있는지. 확인하지 못하면 없다고 본다(막지 않음). }
function AppIsRunning(): Boolean;
var
  ResultCode: Integer;
  Folder: String;
begin
  Folder := WizardDirValue + '\';
  StringChangeEx(Folder, '''', '''''', True);
  Result := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -NonInteractive -Command "if (Get-Process python, pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -and ' +
    '$_.Path.StartsWith(''' + Folder + ''', [StringComparison]::OrdinalIgnoreCase) }) { exit 3 }"',
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 3);
  Log(Format('앱 실행 중 확인: 코드 %d', [ResultCode]));
end;

{ 앱을 켜 둔 채 덮어쓰면 실행 중인 앱의 파일이 바뀌고, 끝난 뒤 '바로 실행'으로 앱이 하나 더 뜬다 → 닫고 다시 시도하게 한다.
  '무시'로 계속할 수 있다(확인이 틀렸을 때 설치가 막히지 않게). 반환: 계속해도 되면 True.
  주의: 이 구역에서도 줄 맨 앞에 대괄호가 오면 Inno Setup이 구역 표시로 읽어 컴파일이 멈춘다. }
function AppClosedOrIgnored(): Boolean;
var
  Answer: Integer;
begin
  Result := True;
  while AppIsRunning() do
  begin
    Answer := SuppressibleMsgBox('GenAI Lab이 켜져 있습니다.' + NL +
      '켜 둔 채로 계속하면 실행 중인 앱의 파일이 바뀌고, 끝난 뒤 앱이 하나 더 뜰 수 있습니다.' + NL + NL +
      '앱 창을 닫은 뒤 [다시 시도]를 눌러 주세요. ([중단] = 이 화면에 머묾, [무시] = 그대로 계속)', mbError, MB_ABORTRETRYIGNORE, IDIGNORE);
    if Answer = IDIGNORE then
      exit;
    if Answer <> IDRETRY then
    begin
      Result := False;
      exit;
    end;
  end;
end;

function DownloadRuntime(): Boolean;
var
  Done: Boolean;
begin
  Result := False;
  Done := False;
  DownloadPage.Show;
  try
    repeat
      QueueRuntimeParts;
      try
        DownloadPage.Download;
        Result := True;
        Done := True;
      except
        if DownloadPage.AbortedByUser then
          Done := True
        else if SuppressibleMsgBox('실행 환경을 받지 못했습니다.' + NL + GetExceptionMessage + NL + NL +
                  '다시 시도할까요? (이미 받은 조각은 다시 받지 않습니다)', mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
          Done := True;
      end;
    until Done;
  finally
    DownloadPage.Hide;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Free, Total: Int64;
  FreeGiB: Integer;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    if GetSpaceOnDisk64(ExtractFileDrive(WizardDirValue) + '\', Free, Total) then
    begin
      FreeGiB := Free div 1073741824;
      if FreeGiB < StopFreeGiB then
      begin
        MsgBox(Format('설치할 드라이브의 빈 공간이 %d GB입니다. 실행 환경을 받아 풀려면 %d GB 이상 필요합니다.', [FreeGiB, StopFreeGiB]) +
          NL + '공간을 비우거나 다른 드라이브를 고른 뒤 다시 시도해 주세요.', mbError, MB_OK);
        Result := False;
      end
      else if FreeGiB < WarnFreeGiB then
        Result := SuppressibleMsgBox(Format('빈 공간이 %d GB입니다. 설치는 되지만, 모델(약 7GB)까지 받기에는 부족할 수 있습니다.', [FreeGiB]) +
          NL + NL + '계속할까요?', mbConfirmation, MB_YESNO, IDYES) = IDYES;
    end;
  end
  else if CurPageID = wpReady then
  begin
    if not AppClosedOrIgnored() then
    begin
      Result := False;
      exit;
    end;
    RuntimeAlreadyInstalled := InstalledRuntimeMatches();
    if not RuntimeAlreadyInstalled then
      Result := DownloadRuntime();
  end;
end;

procedure DeleteParts;
var
  I: Integer;
begin
  for I := 0 to PartNames.Count - 1 do
    DeleteFile(ExpandConstant('{tmp}\') + PartNames[I]);
end;

{ 받은 조각 → 합치기 → 전체 SHA-256 대조 → 풀기. 실패하면 설치를 시작하지 않고 이유를 보여 준다(수동 복사로 넘어가지 않음). }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Progress: TOutputProgressWizardPage;
  Command, Zip, Target: String;
  I, ResultCode: Integer;
begin
  Result := '';
  if RuntimeAlreadyInstalled then
    exit;
  if PartNames.Count <> PartCount then
  begin
    Result := '실행 환경 조각 목록이 맞지 않습니다. 설치 파일을 다시 받아 주세요.';
    exit;
  end;
  Target := ExpandConstant('{app}');
  Zip := ExpandConstant('{tmp}\') + ZipName;
  Progress := CreateOutputProgressPage('실행 환경 준비', '받은 실행 환경을 확인하고 푸는 중입니다. 몇 분 걸릴 수 있습니다.');
  Progress.Show;
  try
    Progress.SetText('받은 조각을 합치는 중입니다...', '');
    Progress.SetProgress(1, 4);
    Command := '/c copy /b ';
    for I := 0 to PartNames.Count - 1 do
    begin
      if I > 0 then
        Command := Command + '+';
      Command := Command + '"' + ExpandConstant('{tmp}\') + PartNames[I] + '"';
    end;
    Command := Command + ' "' + Zip + '" >nul';
    if not Exec(ExpandConstant('{cmd}'), Command, '', SW_HIDE, ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
    begin
      Result := Format('실행 환경 조각을 합치지 못했습니다(코드 %d).', [ResultCode]);
      exit;
    end;
    DeleteParts;
    Progress.SetText('받은 실행 환경을 확인하는 중입니다(SHA-256)...', '');
    Progress.SetProgress(2, 4);
    if CompareText(GetSHA256OfFile(Zip), ZipSha256) <> 0 then
    begin
      DeleteFile(Zip);
      Result := '받은 실행 환경이 손상되었습니다(SHA-256 불일치). 설치를 다시 시작해 주세요.';
      exit;
    end;
    Progress.SetText('실행 환경을 푸는 중입니다(1~3분)...', Target);
    Progress.SetProgress(3, 4);
    ForceDirectories(Target);
    DelTree(Target + '\runtime-main', True, True, True);
    DelTree(Target + '\runtime-pose', True, True, True);
    if not Exec(ExpandConstant('{sys}\tar.exe'), '-xf "' + Zip + '" -C "' + Target + '"', '', SW_HIDE, ewWaitUntilTerminated, ResultCode)
       or (ResultCode <> 0) or not FileExists(Target + '\runtime-main\python.exe') or not FileExists(Target + '\runtime-pose\python.exe') then
    begin
      DelTree(Target + '\runtime-main', True, True, True);
      DelTree(Target + '\runtime-pose', True, True, True);
      Result := Format('실행 환경을 풀지 못했습니다(코드 %d). 빈 공간과 설치 위치를 확인해 주세요.', [ResultCode]);
      exit;
    end;
    Progress.SetProgress(4, 4);
  finally
    DeleteFile(Zip);
    Progress.Hide;
  end;
end;

{ 지우기: 모델 폴더(기본 위치)와 설정·캐릭터 기억은 물어보고 지운다. 다른 위치를 고른 모델 폴더는 지우지 않는다. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Models, Settings: String;
begin
  if CurUninstallStep <> usPostUninstall then
    exit;
  Models := ExpandConstant('{localappdata}\GenAILab\models');
  if DirExists(Models) and (SuppressibleMsgBox('받은 모델 폴더(약 7GB)도 지울까요?' + NL + Models, mbConfirmation,
      MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES) then
    DelTree(Models, True, True, True);
  Settings := ExpandConstant('{userappdata}\GenAILab');
  if DirExists(Settings) and (SuppressibleMsgBox('설정과 캐릭터 기억도 지울까요?' + NL + Settings, mbConfirmation,
      MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES) then
    DelTree(Settings, True, True, True);
end;
