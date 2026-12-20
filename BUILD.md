# Сборка MotionLab

Пользовательские версии — DEB и переносимый архив. Пакеты исходников для разработки имеют расширение ZIP. Для занятий достаточно одной сборки.

## Ubuntu 24.04 x86_64
На сборочной машине нужны Python 3.12, venv, системные зависимости из scripts/ubuntu-deps.txt, Git, curl, ffmpeg, dpkg-deb и tar. Системные компоненты устанавливает администратор. Команды для чистого клона выполняются из корня проекта.

```bash
sudo apt update
sudo apt install -y $(cat scripts/ubuntu-deps.txt) git curl ffmpeg
bash scripts/setup.sh
source .venv/bin/activate
python -m pip install pyinstaller==6.22.3
bash scripts/model.sh
bash scripts/sport_sample.sh
python -m pytest -q -W error
python -m motionlab.experiments
python -m motionlab.sport.bench
bash packaging/linux.sh
```

Сценарии ресурсов проверяют SHA-256 исходных данных. При работе с ZIP используйте уже имеющиеся pose.task и sample.webm. Для восстановления cmu.json нужны отдельные исходные C3D и ezc3d, описанные в [SPORT_SOURCES.md](SPORT_SOURCES.md). Они не требуются для обычной сборки. Перед публикацией проверьте происхождение всех материалов и [условия распространения](packaging/COMPONENTS.md). Не заменяйте sample.webm личной записью.

[PyInstaller](https://pyinstaller.org/en/stable/operating-mode.html) собирает каталог build/portable/MotionLab. В нём оба интерфейса, модель, примеры, библиотеки, справка, ADB и scrcpy 5.0.1. Копирование одного бинарного файла недостаточно. Параметр --pack-only пригоден только после сборки неизменённых кода и ресурсов. Для чистой сборки не указывайте его. В dist появятся MotionLab-Linux-x64.tar.gz, MotionLab-Ubuntu24-amd64.deb и SPORT-SHA256SUMS.

## Проверка готовых пакетов без Python
```bash
(cd dist && sha256sum -c SPORT-SHA256SUMS)
QT_QPA_PLATFORM=offscreen build/portable/MotionLab/MotionLab --check
docker build -t motionlab-test-ubuntu24:local - < packaging/Dockerfile.test
bash packaging/test_install.sh
```

Образ с минимальными графическими библиотеками и Xvfb собирается при наличии сети. Испытание запускается в одноразовом Ubuntu 24.04 без сети, камер, микрофона и системного python3. В контейнер подключаются только два пакета для чтения. После dpkg -i исполняемый файл запускается от непривилегированного пользователя. DEB удаляется, архив распаковывается и проверяется тем же способом. Для каждого варианта требуется строка MotionLab OK. Проверяются обработка 180 кадров примера через спортивный мастер, сохранение, история, кадры двух окон просмотра и виртуальный опыт лаборатории на 180 кадрах. Это не испытание аппаратных камер, реального дисплея или GPU. Для проверки только каталога используйте bash packaging/test_linux.sh.

DEB помещает программу в /opt/MotionLab, создаёт два ярлыка. Системный Python не требуется. Для ручной установки на целевом компьютере достаточно центра приложений или команды `sudo apt install ./MotionLab-Ubuntu24-amd64.deb` в папке пакета. В переносимой версии есть пользовательский сценарий add-shortcuts.sh. При необходимости администратор устанавливает недостающие системные библиотеки из строки Depends пакета DEB. При удалении программы локальные тренировки остаются у пользователя.

## Исходники
После коммита соберите оба ZIP. Используется содержимое HEAD, включая техническую документацию, схему KiCad, сценарии упаковки, CI и тесты. Внешние ресурсы — проверенные инструменты scrcpy, модель и демонстрационный клип. Убедитесь, что dist/wheels содержит только пакеты текущего requirements.txt для целевой Ubuntu.

```bash
python -m pip download --only-binary=:all: -r requirements.txt -d dist/wheels
python scripts/journal.py
python scripts/package.py build/scrcpy-linux-x86_64-v5.0.1.tar.gz
(cd dist && sha256sum -c *.zip.sha256)
```

Для MotionLab-Ubuntu24.zip установка зависимостей Python возможна без сети. Системные пакеты устанавливаются отдельно. MotionLab-Light.zip требует доступ к индексу Python или локальный кэш. В обоих вариантах распакуйте в новый каталог, проверьте sha256sum -c SHA256SUMS и выполните bash scripts/setup.sh. Живые записи, каталоги runs, .venv и рабочие данные тренирующихся в ZIP не входят.

## Windows x64
Готова конфигурация для отдельного запуска на Windows. На Windows 10/11 x64 установите Python 3.12 x64 с py launcher, PowerShell 7 и FFmpeg с libvpx-vp9 в PATH. Для установки с ярлыками нужен ISCC.exe из Inno Setup 6 в PATH. В чистом клоне запустите в PowerShell 7

```powershell
./packaging/windows.ps1
```

Сценарий готовит .venv, проверяет контрольные суммы модели, видео и официального архива scrcpy, запускает группу тестов и PyInstaller. После проверки MotionLab.exe --check создаёт dist/MotionLab-Windows-x64.zip. При наличии ISCC.exe также создаётся MotionLab-Setup.exe. Для инженерного режима служит Lab.cmd или MotionLab.exe --lab. Сценарий .github/workflows/windows.yml запускается вручную или как часть общего выпуска. В среде windows-2022 он проверяет переносимую сборку, тихую установку, запуск и удаление приложения. Наличие рецепта не подтверждает совместимость колёс, кодеков, Qt Multimedia, DirectShow и драйверов ADB. До выпуска проверьте на чистой Windows без Python оба интерфейса, профиль с кириллическим путём, реальное видео, внешнюю UVC и Android, установку и удаление. Сборка Windows выполняется на Windows.

## Изменения 1.1
Модель и sample.webm остаются отдельными проверяемыми ресурсами. Проекции DVIDS, изображения студии, локальные начертания Manrope и текст OFL поставляются вместе с исходниками. Загрузка исходных видео DVIDS для установки не требуется. Linux-сценарий использует архив из vendor при его наличии и сверяет SHA-256 перед распаковкой. В Git берётся ревизия HEAD, в архиве исходников — REVISION.txt. Ключ --check дополнительно проверяет три карточки и извлечение цикла из каждого нового образца. Windows использует тот же spec и выполняет тесты калистеники. Перед публикацией пакетов на целевой платформе выполнить полный протокол выше.

## GitHub Releases

В Actions запустите **MotionLab release** на ветке для проверки обеих платформ без публикации. Для выпуска отправьте тег вида `sport-v1.1.0` на проверенной ревизии. Версия должна соответствовать значениям в packaging/linux.sh и packaging/MotionLab.iss.

Сценарий .github/workflows/release.yml публикует релиз только для тега после успешных проверок обеих систем. В релиз входят установщик EXE, переносимый ZIP для Windows, DEB, архив TAR.GZ для Ubuntu и SHA256SUMS. В Linux для проверки всех загруженных файлов выполните `sha256sum -c SHA256SUMS`. В PowerShell используйте `Get-FileHash .\MotionLab-Setup.exe -Algorithm SHA256` и сопоставьте значение с SHA256SUMS.
