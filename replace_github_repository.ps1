# Replace the visible contents of the existing GitHub repository with this
# clean XGBoost deployment package. Run this script only from this folder.

$ErrorActionPreference = 'Stop'
$expected = 'REPLACE'
$answer = Read-Host "This force-replaces master in pengjiang-njtech/biomass-h2-optimisation. Type $expected to continue"
if ($answer -cne $expected) {
    Write-Host 'Cancelled. No remote changes were made.'
    exit 0
}

$repoUrl = 'https://github.com/pengjiang-njtech/biomass-h2-optimisation.git'
git init
git branch -M master
git remote remove origin 2>$null
git remote add origin $repoUrl
git add .
git commit -m 'Replace RF deployment with compact XGBoost platform'
git push --force origin master

Write-Host 'Upload complete. Reboot the linked Streamlit Community Cloud app.'
