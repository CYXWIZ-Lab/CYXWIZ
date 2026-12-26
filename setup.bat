@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM CyxWiz Setup Script for Windows
REM ============================================================================
REM This script checks for required dependencies and sets up the build environment
REM for the CyxWiz project on Windows.
REM
REM Requirements checked:
REM   - Visual Studio 2022 or 2026 (with C++ tools)
REM   - CMake 3.20+
REM   - Python 3.12-3.13 (optional)
REM   - vcpkg (will be cloned and bootstrapped if missing)
REM ============================================================================

echo.
echo ============================================================================
echo CyxWiz Setup Script for Windows
echo ============================================================================
echo.

set ERROR_COUNT=0
set WARNING_COUNT=0

REM ============================================================================
REM Check for Visual Studio 2022 or 2026 (versions 17 and 18)
REM ============================================================================
echo [1/4] Checking for Visual Studio 2022 or 2026...
set VS_MAJOR=0
if defined VisualStudioVersion for /f "delims=." %%a in ("%VisualStudioVersion%") do set VS_MAJOR=%%a
where cl.exe >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] No Visual Studio C++ compiler in PATH
    echo.
    echo Please install Visual Studio 2022 or 2026 with the C++ Desktop Development workload:
    echo https://visualstudio.microsoft.com/downloads/
    echo.
    echo After installation, run this script from its "Developer Command Prompt"
    set /a ERROR_COUNT+=1
) else if %VS_MAJOR% LSS 17 (
    echo [ERROR] This is not a prompt of Visual Studio 2022 or 2026
    echo Run this script from the "Developer Command Prompt" of one of them
    set /a ERROR_COUNT+=1
) else (
    echo [OK] Visual Studio found: version %VisualStudioVersion%
)
echo.

REM ============================================================================
REM Check for CMake 3.20+
REM ============================================================================
echo [2/4] Checking for CMake 3.20+...
where cmake >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] CMake not found in PATH
    echo.
    echo Please install CMake 3.20 or later:
    echo https://cmake.org/download/
    echo.
    echo Add CMake to your PATH during installation
    set /a ERROR_COUNT+=1
) else (
    for /f "tokens=3" %%i in ('cmake --version ^| findstr /C:"version"') do set CMAKE_VERSION=%%i
    echo [OK] CMake found: version !CMAKE_VERSION!

    REM Check version (basic check for 3.20+)
    for /f "tokens=1,2 delims=." %%a in ("!CMAKE_VERSION!") do (
        if %%a LSS 3 (
            echo [ERROR] CMake version too old. Need 3.20+, found !CMAKE_VERSION!
            set /a ERROR_COUNT+=1
        ) else if %%a EQU 3 (
            if %%b LSS 20 (
                echo [ERROR] CMake version too old. Need 3.20+, found !CMAKE_VERSION!
                set /a ERROR_COUNT+=1
            )
        )
        set "CMAKE_NUMBER=%%a"
        if %%b LSS 10 (set "CMAKE_NUMBER=!CMAKE_NUMBER!0%%b") else (set "CMAKE_NUMBER=!CMAKE_NUMBER!%%b")
        if %VS_MAJOR% GEQ 18 if !CMAKE_NUMBER! LSS 402 (
            echo [ERROR] Visual Studio 2026 needs CMake 4.2 or later, found !CMAKE_VERSION!
            set /a ERROR_COUNT+=1
        )
    )
)
echo.

REM ============================================================================
REM Check for Python 3.12-3.13 (optional)
REM ============================================================================
echo [3/4] Checking for Python 3.12-3.13 ^(optional^)...
REM The versions the root CMake configuration accepts: the Python in PATH, or one the "py" launcher knows
set "PYTHON_VERSION="
for %%c in ("python" "py -3.12" "py -3.13") do if not defined PYTHON_VERSION (
    for /f "tokens=2" %%i in ('%%~c --version 2^>nul') do (
        for /f "tokens=1,2 delims=." %%a in ("%%i") do if "%%a.%%b"=="3.12" (set "PYTHON_VERSION=%%i") else if "%%a.%%b"=="3.13" (set "PYTHON_VERSION=%%i")
    )
)
if defined PYTHON_VERSION (
    echo [OK] Python found: version !PYTHON_VERSION!
) else (
    echo [WARNING] Python 3.12 or 3.13 not found
    echo.
    echo Python is optional but recommended for scripting support.
    echo Download from: https://www.python.org/downloads/
    set /a WARNING_COUNT+=1
)
echo.

REM ============================================================================
REM Setup vcpkg
REM ============================================================================
echo [4/4] Setting up vcpkg...

REM The vcpkg commit the libraries are pinned to. A newer vcpkg brings a newer
REM CMake, which some of the pinned libraries do not build with.
set "VCPKG_COMMIT="
for /f "tokens=2 delims=:, " %%a in ('findstr /c:"builtin-baseline" vcpkg.json') do set "VCPKG_COMMIT=%%~a"

if exist "vcpkg\.git" (
    echo [OK] vcpkg repository already exists
    set "VCPKG_HEAD="
    for /f %%a in ('git -C vcpkg rev-parse HEAD') do set "VCPKG_HEAD=%%a"
    if not "!VCPKG_HEAD!"=="!VCPKG_COMMIT!" (
        echo [WARNING] vcpkg is not at the commit vcpkg.json names. If a library fails to build, run:
        echo     git -C vcpkg checkout !VCPKG_COMMIT!
        echo     vcpkg\bootstrap-vcpkg.bat
        set /a WARNING_COUNT+=1
    )
) else (
    echo [INFO] Cloning vcpkg repository...
    git clone https://github.com/microsoft/vcpkg.git
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to clone vcpkg repository
        echo.
        echo Make sure git is installed and accessible
        set /a ERROR_COUNT+=1
        goto :summary
    )
    git -C vcpkg checkout --quiet !VCPKG_COMMIT!
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to check out vcpkg commit !VCPKG_COMMIT!
        set /a ERROR_COUNT+=1
        goto :summary
    )
    echo [OK] vcpkg cloned successfully
)

if exist "vcpkg\vcpkg.exe" (
    echo [OK] vcpkg already bootstrapped
) else (
    echo [INFO] Bootstrapping vcpkg...
    call vcpkg\bootstrap-vcpkg.bat
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to bootstrap vcpkg
        set /a ERROR_COUNT+=1
        goto :summary
    )
    echo [OK] vcpkg bootstrapped successfully
)

echo.
echo [OK] vcpkg is ready
echo Dependencies are restored by CMake into the selected build tree.
echo.

REM ============================================================================
REM Summary
REM ============================================================================
:summary
echo ============================================================================
echo Setup Summary
echo ============================================================================
echo.

if %ERROR_COUNT% GTR 0 (
    echo [FAILED] Setup completed with %ERROR_COUNT% error^(s^) and %WARNING_COUNT% warning^(s^)
    echo.
    echo Please fix the errors above and run this script again.
    echo.
    exit /b 1
) else if %WARNING_COUNT% GTR 0 (
    echo [WARNING] Setup completed with %WARNING_COUNT% warning^(s^)
    echo.
    echo The warnings above are for optional components.
    echo You can proceed with the build, but some features may be unavailable.
    echo.
) else (
    echo [SUCCESS] Build toolchain setup is ready!
    echo.
)

echo Next Steps:
echo   1. Build the project:
echo      build.bat
echo.
echo   2. Build specific components:
echo      build.bat --engine           ^(Build only Engine^)
echo      build.bat --server-node      ^(Build only Server Node^)
echo.
echo   3. Build in Debug mode:
echo      build.bat --debug
echo.
echo   4. For more options:
echo      build.bat --help
echo.
echo ============================================================================

if %ERROR_COUNT% GTR 0 (
    exit /b 1
)

endlocal
