@echo off
cd /d "%~dp0\.."
set JAVA_EXE=C:\Users\DELL\.jdks\openjdk-26.0.2\bin\java.exe
if not exist "%JAVA_EXE%" set JAVA_EXE=java
set CP=out\production\iFogSim_7;jars\*;jars\commons-math3-3.5\commons-math3-3.5.jar
if not exist "out\production\iFogSim_7\org\fog\test\perfeval\RunDqnMultiEpisode.class" (
  echo ERREUR: classe non compilee. Dans IntelliJ: Build -^> Rebuild Project
  exit /b 1
)
echo Lancement RunDqnMultiEpisode 120 notrain
"%JAVA_EXE%" -Xmx4g -cp "%CP%" org.fog.test.perfeval.RunDqnMultiEpisode 120 notrain
