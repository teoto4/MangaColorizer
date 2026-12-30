"""Optional Windows shortcuts. Published PNGs and receipts stay in Result/Books."""
import json
import os
from pathlib import Path
import subprocess

from mip.cloth_book import child, ensure

LIBRARY='MangaColorizer — Раскраски'
_LINKS=r"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
foreach ($job in (ConvertFrom-Json -InputObject $env:MANGA_READING_LINKS)) {
    if (-not (Test-Path -LiteralPath $job.source)) { throw 'Target missing' }
    if (-not (Test-Path -LiteralPath $job.dest)) {
        $link = $shell.CreateShortcut($job.dest)
        $link.TargetPath = $job.source
        $link.WorkingDirectory = $job.base
        $link.Save()
    }
    if ($shell.CreateShortcut($job.dest).TargetPath -ne $job.source) {
        throw 'A shortcut already points elsewhere'
    }
}
"""


def directory(desktop, book, edition):
    return child(child(child(desktop,LIBRARY),book),edition or 'Основное издание')


def shortcuts(desktop,base,book,edition):
    out=directory(desktop,book,edition)
    targets=[('Original','Original'),('Remake','Remake'),('Сравнить','Review.html'),
             ('Fix 3.0','Fix 3.0.cmd'),('Папка книги',None)]
    for label,filename in (('Предыдущая и новая','Compare.html'),('Контроль цвета','Quality.html')):
        if child(base,filename).is_file():
            targets.append((label,filename))
    jobs=[]
    for label,filename in targets:
        target=child(base,filename) if filename else base
        ensure(target.exists(),'Нет файла или папки для ярлыка.')
        jobs.append(dict(source=str(target),dest=str(child(out,label+'.lnk')),base=str(base)))
    return jobs


def desktop_path():
    import ctypes
    buf=ctypes.create_unicode_buffer(260)
    result=ctypes.windll.shell32.SHGetFolderPathW(None,0x10,None,0,buf)
    ensure(result==0 and buf.value and Path(buf.value).is_dir(),'Рабочий стол недоступен.')
    return Path(buf.value).resolve()


def link_if_enabled(root,base,book,edition):
    if os.name!='nt' or not (root/'Config/Local/desktop-books.enabled').is_file():
        return ''
    try:
        desktop=desktop_path()
        jobs=shortcuts(desktop,base,book,edition)
        directory(desktop,book,edition).mkdir(parents=True,exist_ok=True)
        shell=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
        subprocess.run([str(shell),'-NoProfile','-NonInteractive','-WindowStyle','Hidden',
                        '-Command',_LINKS],check=True,capture_output=True,timeout=20,
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       env={**os.environ,'MANGA_READING_LINKS':json.dumps(jobs,ensure_ascii=False)})
    except (subprocess.SubprocessError,OSError,ValueError):
        return 'Страницы сохранены. Проверьте ярлыки в папке '+LIBRARY+'.'
    return ''
