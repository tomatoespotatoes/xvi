@echo off
setlocal
"%~dp0rafer-rdna4.exe" --qwen %*
exit /b %ERRORLEVEL%
