@echo off
REM ============================================================================
REM CyxWiz Build Script for Windows
REM ============================================================================
REM This script builds the CyxWiz project components with the newest Visual Studio
REM installed (2022 or 2026).
REM
REM Usage: build.bat [options]
REM
REM Options:
REM   --help, -h           Show help message
REM   --debug              Build in Debug mode (default: Release)
REM   --clean              Clean build directory before building
REM   --engine             Build only Engine component
REM   --server-node        Build only Server Node component
REM   --build-dir PATH     Use a compatible existing or custom build tree
REM   -j N                 Use N parallel jobs, for the vcpkg libraries too (default: 8)
REM ============================================================================

setlocal enabledelayedexpansion

REM Parse command line arguments
set BUILD_TYPE=Release
set BUILD_TARGET=all
set CLEAN_BUILD=0
set PARALLEL_JOBS=8
set BUILD_ENGINE=ON
set BUILD_SERVER_NODE=ON
set "BUILD_DIR_OVERRIDE="

:parse_args
if "%~1"=="" goto end_parse
if /i "%~1"=="--help" goto show_help
if /i "%~1"=="-h" goto show_help
if /i "%~1"=="--debug" (
    set BUILD_TYPE=Debug
    shift
    goto parse_args
)
if /i "%~1"=="--clean" (
    set CLEAN_BUILD=1
    shift
    goto parse_args
)
if /i "%~1"=="--engine" (
    set BUILD_TARGET=engine
    set BUILD_ENGINE=ON
    set BUILD_SERVER_NODE=OFF
    shift
    goto parse_args
)
if /i "%~1"=="--server-node" (
    set BUILD_TARGET=server-node
    set BUILD_ENGINE=OFF
    set BUILD_SERVER_NODE=ON
    shift
    goto parse_args
)
if /i "%~1"=="--build-dir" (
    if "%~2"=="" (
        echo [ERROR] --build-dir requires a path
        exit /b 1
    )
    set "BUILD_DIR_OVERRIDE=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="-j" (
    set PARALLEL_JOBS=%~2
    if not defined VCPKG_MAX_CONCURRENCY set VCPKG_MAX_CONCURRENCY=%~2
    shift
    shift
    goto parse_args
)
echo [ERROR] Unknown option: %~1
echo Run 'build.bat --help' for usage
exit /b 1

:show_help
echo.
echo ============================================================================
echo CyxWiz Build Script
echo ============================================================================
echo.
echo Usage: build.bat [options]
echo.
echo Options:
echo   --help, -h           Show this help message
echo   --debug              Build in Debug mode (default: Release)
echo   --clean              Clean build directory before building
echo   --engine             Build only Engine component
echo   --server-node        Build only Server Node component
echo   --build-dir PATH     Use a compatible existing or custom build tree
echo   -j N                 Use N parallel jobs, for the vcpkg libraries too (default: 8)
echo.
echo Examples:
echo   build.bat                    Build all components in Release mode
echo   build.bat --debug            Build all in Debug mode
echo   build.bat --server-node      Build only Server Node
echo   build.bat --debug --engine --build-dir build
echo   build.bat --clean            Clean build and rebuild all
echo   build.bat -j 16              Build with 16 parallel jobs
echo.
echo ============================================================================
exit /b 0

:end_parse

if defined BUILD_DIR_OVERRIDE (
    set "BUILD_DIR=%BUILD_DIR_OVERRIDE%"
) else if /i "%BUILD_TYPE%"=="Debug" (
    set "BUILD_DIR=build\windows-debug"
) else (
    set "BUILD_DIR=build\windows-release"
)

REM Record start time
set START_TIME=%TIME%

echo.
echo ============================================================================
echo CyxWiz Build Script for Windows
echo ============================================================================
echo.

echo Configuration:
echo   Build Type:      %BUILD_TYPE%
echo   Components:      %BUILD_TARGET%
echo   Build Directory: %BUILD_DIR%
echo   Parallel Jobs:   %PARALLEL_JOBS%
echo   Clean Build:     %CLEAN_BUILD%
echo.
echo ============================================================================
echo.

REM Check if setup was run
if not exist "vcpkg\vcpkg.exe" (
    echo [ERROR] vcpkg not found!
    echo.
    echo Please run setup.bat first to install dependencies.
    echo.
    exit /b 1
)

REM Clean build if requested
if %CLEAN_BUILD%==1 (
    for %%I in ("%BUILD_DIR%") do set "BUILD_DIR_FULL=%%~fI"
    for %%I in (".") do set "PROJECT_DIR_FULL=%%~fI"
    if /i "!BUILD_DIR_FULL!"=="!PROJECT_DIR_FULL!" (
        echo [ERROR] Refusing to clean the repository root
        exit /b 1
    )
    echo [CLEAN] Cleaning build directory...
    if exist "%BUILD_DIR%" (
        rmdir /s /q "%BUILD_DIR%"
    )
    echo [OK] Build directory cleaned
    echo.
)

REM ============================================================================
REM Step 1: Configure CMake
REM ============================================================================
echo [1/3] Configuring CMake...
set CMAKE_START=%TIME%
echo.

set "CMAKE_GENERATOR_ARGS="
set "CMAKE_TOOLCHAIN_ARGS="
set "CMAKE_TRIPLET_ARGS="
if exist "%BUILD_DIR%\CMakeCache.txt" (
    echo [INFO] Reusing generator and platform from %BUILD_DIR%\CMakeCache.txt
) else (
    REM No -G: CMake takes the newest Visual Studio installed. One that is not
    REM installed is only refused after vcpkg has built every library.
    set "CMAKE_GENERATOR_ARGS=-A x64"
    set "CMAKE_TOOLCHAIN_ARGS=-DCMAKE_TOOLCHAIN_FILE=vcpkg/scripts/buildsystems/vcpkg.cmake"
    REM A new Release tree takes release libraries only: vcpkg builds each one
    REM twice otherwise. A tree that exists keeps the libraries it has.
    if /i "%BUILD_TYPE%"=="Release" set CMAKE_TRIPLET_ARGS=-DVCPKG_OVERLAY_TRIPLETS="%CD%\vcpkg-triplets\release-only"
    call :free_space_gb
    if !FREE_GB! LSS 25 (
        echo [WARNING] This drive has !FREE_GB! GB free. A first build of a fresh clone needs
        echo           about 25 GB, most of it for the vcpkg libraries.
        echo.
    )
)

REM What vcpkg says of the libraries; one of an earlier run says nothing of this one.
set "LIBRARY_LOG=%BUILD_DIR%\vcpkg-manifest-install.log"
if exist "%LIBRARY_LOG%" del "%LIBRARY_LOG%"

REM The overlay folder as an absolute path: CMake keeps it as given, and a
REM rebuild that re-runs CMake by itself does so from the build folder.
cmake -B "%BUILD_DIR%" -S . ^
    %CMAKE_GENERATOR_ARGS% ^
    %CMAKE_TOOLCHAIN_ARGS% ^
    %CMAKE_TRIPLET_ARGS% ^
    -DCMAKE_BUILD_TYPE=%BUILD_TYPE% ^
    -DVCPKG_OVERLAY_PORTS="%CD%\vcpkg-ports" ^
    -DCYXWIZ_BUILD_ENGINE=%BUILD_ENGINE% ^
    -DCYXWIZ_BUILD_SERVER_NODE=%BUILD_SERVER_NODE% ^
    -DCYXWIZ_BUILD_TESTS=ON

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] CMake configuration failed!
    echo.
    call :free_space_gb
    set "LIBRARY="
    set "DOWNLOAD_FAILED="
    if exist "%LIBRARY_LOG%" (
        for /f "tokens=3 delims=: " %%L in ('findstr /b /c:"error: building " "%LIBRARY_LOG%"') do set "LIBRARY=%%L"
        findstr /c:"Download failed" "%LIBRARY_LOG%" >nul && set "DOWNLOAD_FAILED=1"
    )
    if !FREE_GB! LSS 5 (
        echo [ERROR] This drive has !FREE_GB! GB free, which is probably why: a library that
        echo         runs out of space is reported as failed to build. Free some space and
        echo         run the same command again; the libraries built so far are kept.
    ) else if defined LIBRARY (
        if defined DOWNLOAD_FAILED (
            echo [ERROR] The source of the library !LIBRARY! could not be downloaded: its server
            echo         refused or did not answer. The line with "curl:" above says which. Wait
            echo         a few minutes and run the same command again; the libraries built so
            echo         far are kept.
        ) else (
            echo [ERROR] The library !LIBRARY! did not build. What went wrong is above, before
            echo         "error: building !LIBRARY!", and in vcpkg\buildtrees\!LIBRARY!\.
            echo         Messages after it about the compiler only follow from it.
        )
    ) else (
        echo Common fixes:
        echo   1. Run setup.bat to ensure vcpkg is installed
        echo   2. Check that Visual Studio 2022 or 2026 is installed
        echo   3. Try: build.bat --clean
    )
    echo.
    exit /b 1
)

set CMAKE_END=%TIME%
call :calculate_time "%CMAKE_START%" "%CMAKE_END%" CMAKE_DURATION
echo.
echo [OK] CMake configured successfully ^(%CMAKE_DURATION%^)
echo.

REM ============================================================================
REM Step 2: Build C++ components
REM ============================================================================
echo [2/3] Building C++ components...
set CPP_START=%TIME%
echo.

if /i "%BUILD_TARGET%"=="all" (
    cmake --build "%BUILD_DIR%" --config %BUILD_TYPE% -j %PARALLEL_JOBS%
) else if /i "%BUILD_TARGET%"=="server-node" (
    cmake --build "%BUILD_DIR%" --config %BUILD_TYPE% --target cyxwiz-server-daemon cyxwiz-server-gui cyxwiz-node cyxwiz-node-job cyxwiz-node-starter -j %PARALLEL_JOBS%
) else (
    cmake --build "%BUILD_DIR%" --config %BUILD_TYPE% --target cyxwiz-engine -j %PARALLEL_JOBS%
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] C++ build failed!
    echo.
    exit /b 1
)

set CPP_END=%TIME%
call :calculate_time "%CPP_START%" "%CPP_END%" CPP_DURATION
echo.
echo [OK] C++ build completed ^(%CPP_DURATION%^)
echo.

REM ============================================================================
REM Step 3: Build Summary
REM ============================================================================
:build_summary
set END_TIME=%TIME%
call :calculate_time "%START_TIME%" "%END_TIME%" TOTAL_DURATION

echo ============================================================================
echo [3/3] Build Summary
echo ============================================================================
echo.
echo Total Time: %TOTAL_DURATION%
echo.

if /i "%BUILD_TARGET%"=="all" (
    echo Executables:
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-engine.exe" (
        echo   Engine:         %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-engine.exe
    )
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-daemon.exe" (
        echo   Server daemon:  %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-daemon.exe
    )
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-gui.exe" (
        echo   Server GUI:     %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-gui.exe
    )
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-node.exe" (
        echo   Node commands:  %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-node.exe
    )
) else if /i "%BUILD_TARGET%"=="engine" (
    echo Executable:
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-engine.exe" (
        echo   Engine:         %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-engine.exe
    )
) else if /i "%BUILD_TARGET%"=="server-node" (
    echo Executables:
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-daemon.exe" (
        echo   Server daemon:  %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-daemon.exe
    )
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-gui.exe" (
        echo   Server GUI:     %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-gui.exe
    )
    if exist "%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-node.exe" (
        echo   Node commands:  %BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-node.exe
    )
)

echo.
echo Next Steps:
if /i "%BUILD_TARGET%"=="all" (
    echo   - Run the Engine:         .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-engine.exe
    echo   - Run the Server GUI:     .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-gui.exe
    echo   - Run the daemon:         .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-daemon.exe
    echo   - Its commands:           .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-node.exe help
) else if /i "%BUILD_TARGET%"=="engine" (
    echo   - Run the Engine:         .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-engine.exe
) else if /i "%BUILD_TARGET%"=="server-node" (
    echo   - Run the Server GUI:     .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-gui.exe
    echo   - Run the daemon:         .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-server-daemon.exe
    echo   - Its commands:           .\%BUILD_DIR%\bin\%BUILD_TYPE%\cyxwiz-node.exe help
)

echo.
echo ============================================================================

goto :eof

REM ============================================================================
REM Helper function: the free space of this drive
REM ============================================================================
:free_space_gb
REM FREE_GB in whole GB, 999 when it cannot be read
set FREE_GB=999
for /f %%F in ('powershell -NoProfile -Command "$f=(Get-Item -LiteralPath .).PSDrive.Free; if($f -eq $null){999}else{[math]::Floor($f/1GB)}" 2^>nul') do set FREE_GB=%%F
exit /b 0

REM ============================================================================
REM Helper function to calculate time difference
REM ============================================================================
:calculate_time
REM %3 = the time from %1 to %2, two values of TIME ("17:05:09.41", " 8:05:09.41").
REM 100 before each part keeps 08 and 09 from being read as octal numbers.
setlocal
set /a from=0, to=0
for /f "tokens=1-3 delims=:., " %%a in ("%~1") do set /a "from=(100%%a %% 100)*3600 + (100%%b %% 100)*60 + 100%%c %% 100"
for /f "tokens=1-3 delims=:., " %%a in ("%~2") do set /a "to=(100%%a %% 100)*3600 + (100%%b %% 100)*60 + 100%%c %% 100"
set /a diff=to-from
if %diff% LSS 0 set /a diff+=86400
set /a hours=diff/3600, minutes=diff/60%%60, seconds=diff%%60
set "text=%seconds% sec"
if %diff% GEQ 60 set "text=%minutes% min %text%"
if %hours% GTR 0 set "text=%hours% h %text%"
endlocal & set "%~3=%text%"
goto :eof
