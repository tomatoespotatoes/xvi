@echo off
setlocal
"%~dp0rafer-rdna4.exe" --muse --show-console %*
exit /b %ERRORLEVEL%
