@echo off
setlocal
"%~dp0rafer-rdna4.exe" --muse %*
exit /b %ERRORLEVEL%
