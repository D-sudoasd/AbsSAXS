@echo off
setlocal

where pyw >nul 2>nul
if %ERRORLEVEL%==0 (
    start "" pyw -3 "%~dp0saxsabs_workbench.pyw" %*
    goto :eof
)

where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 "%~dp0saxsabs_workbench.pyw" %*
    goto :eof
)

where pythonw >nul 2>nul
if %ERRORLEVEL%==0 (
    start "" pythonw "%~dp0saxsabs_workbench.pyw" %*
    goto :eof
)

python "%~dp0saxsabs_workbench.pyw" %*

endlocal
