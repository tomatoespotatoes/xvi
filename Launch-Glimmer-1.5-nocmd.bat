@echo off
setlocal
"%~dp0rafer-rdna4.exe" --muse --no-console %*
exit /b %ERRORLEVEL%
