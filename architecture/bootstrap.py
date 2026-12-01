"""Standard-library-only setup of SM7's private environment, including pip repair."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
MIN_PIP = (23, 2)


class SetupError(RuntimeError):
    pass


def failure_hint(details):
    text=str(details).lower()
    if 'winerror 206' in text or 'filename or extension is too long' in text:
        return 'Слишком длинный путь. Переместите проект в более короткую папку и повторите START.cmd.'
    if 'certificate_verify_failed' in text or 'certificate verify failed' in text:
        return 'Не подтверждён HTTPS-сертификат. Проверьте дату Windows и настройки подключения; проверку сертификатов отключать не нужно.'
    if 'winerror 112' in text or 'no space left' in text or 'disk full' in text:
        return 'Недостаточно места на диске. Освободите место и повторите START.cmd.'
    if 'winerror 5' in text or 'access is denied' in text or 'permission denied' in text:
        return 'Нет доступа к файлам. Закройте другие окна СМ7 и проверьте право записи в папку проекта.'
    return 'Проверьте подключение и свободное место, затем повторите START.cmd.'


def run_python(executable, arguments, timeout=600):
    command = [str(executable), '-I', '-X', 'utf8', *map(str, arguments)]
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=timeout,
                                env={**os.environ, 'PYTHONUTF8':'1', 'PYTHONIOENCODING':'utf-8',
                                     'MPLCONFIGDIR':str(ROOT/'.runtime/matplotlib')})
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SetupError(f'Не удалось выполнить проверку Python: {error}') from error
    log = ROOT/'.runtime/setup.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        stream.write(f'\n{datetime.now(timezone.utc).isoformat()} {command!r}\n{result.stdout}\n{result.stderr}\n')
    return result


def checked(executable, arguments, timeout=600):
    result = run_python(executable, arguments, timeout)
    if result.returncode:
        raise SetupError('Не удалось подготовить Python/pip. '+failure_hint(result.stderr or result.stdout)
                         +' Подробности: .runtime/setup.log.')
    return result


def python_info(executable):
    if not Path(executable).is_file():
        return None
    script = ("import sys,json,struct,tkinter,venv,ensurepip,pathlib,os; "
              "print(json.dumps(dict(version=list(sys.version_info[:2]),bits=struct.calcsize('P')*8,"
              "prefix=sys.prefix,base_prefix=sys.base_prefix,base_executable=sys._base_executable,"
              "tcl=tkinter.Tcl().eval('info patchlevel'),"
              "bundled=any((pathlib.Path(ensurepip.__file__).parent/'_bundled').glob('pip-*.whl')),"
              "windowless=os.name!='nt' or pathlib.Path(sys.executable).with_name('pythonw.exe').is_file())))")
    try:
        result=run_python(executable,['-c',script],30)
        info=json.loads(result.stdout) if result.returncode==0 else None
        if info and info['version']==[3,12] and info['bits']==64 and info['bundled'] and info['windowless']:
            return info
    except (SetupError, ValueError, KeyError):
        pass
    return None


def pip_info(executable):
    script="import json,pip; print(json.dumps(dict(version=pip.__version__,location=pip.__file__)))"
    result=run_python(executable,['-c',script],30)
    if result.returncode:
        return None
    try:
        info=json.loads(result.stdout)
        version=re.match(r'^(\d+)\.(\d+)',info['version'])
        if not version or tuple(map(int,version.groups()))<MIN_PIP:
            return None
        if not Path(info['location']).resolve().is_relative_to((ROOT/'.venv').resolve()):
            return None
        smoke=run_python(executable,['-m','pip','--isolated','--version'],30)
        if smoke.returncode or not smoke.stdout.startswith('pip '):
            return None
        return info
    except (ValueError, KeyError, TypeError):
        return None


def ensure_pip(executable):
    info=pip_info(executable)
    if info:
        return info
    print('Восстанавливаю pip из комплекта Python (без интернета)…',flush=True)
    checked(executable,['-m','ensurepip','--upgrade','--default-pip'],180)
    info=pip_info(executable)
    if not info:
        # Dist-info can survive a damaged pip module; ensurepip alone may see it as installed.
        script=("import ensurepip,pathlib,runpy,sys; "
                "wheel=next((pathlib.Path(ensurepip.__file__).parent/'_bundled').glob('pip-*.whl')); "
                "sys.path.insert(0,str(wheel)); "
                "sys.argv=['pip','--isolated','--require-virtualenv','install','--no-index','--no-deps','--force-reinstall',str(wheel)]; "
                "runpy.run_module('pip',run_name='__main__',alter_sys=True)")
        checked(executable,['-c',script],180)
        info=pip_info(executable)
    if not info:
        raise SetupError('Не удалось восстановить pip в отдельной среде проекта. Подробности: .runtime/setup.log.')
    return info


def pip_command(executable, arguments, timeout=600):
    return run_python(executable,['-m','pip','--isolated','--require-virtualenv',
                                 '--disable-pip-version-check','--no-input',*arguments],timeout)


def inspect_environment(executable):
    result=run_python(executable,[ROOT/'environment.py','--check'],90)
    if result.returncode:
        return False
    try:
        if not json.loads(result.stdout).get('ready'):
            return False
    except ValueError:
        return False
    return pip_command(executable,['check'],60).returncode==0


def create_environment(base):
    environment=ROOT/'.venv'
    if environment.exists():
        resolved=environment.resolve()
        if environment.is_symlink() or resolved != ROOT.resolve()/'.venv':
            raise SetupError('Папка .venv перенаправлена за пределы проекта; автоматическое перемещение отменено.')
        backup=ROOT/'.runtime'/('previous-environment-'+uuid.uuid4().hex)
        if not backup.resolve().is_relative_to((ROOT/'.runtime').resolve()):
            raise SetupError('Некорректный путь резервной среды.')
        environment.rename(backup)
        print('Предыдущая среда сохранена в '+str(backup),flush=True)
    print('Создаю отдельную среду программы…',flush=True)
    checked(base,['-m','venv','--without-pip',environment],180)
    executable=environment/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    info=python_info(executable)
    if not info or Path(info['prefix']).resolve()!=environment.resolve() or info['prefix']==info['base_prefix']:
        raise SetupError('Не удалось создать изолированную среду Python 3.12 x64 с tkinter.')
    return executable


def install_dependencies(executable, force=False):
    print('Устанавливаю компоненты СМ7. Это может занять несколько минут…',flush=True)
    common=['install','--only-binary=:all:','--retries','2','--timeout','30',
            '--cache-dir',str(ROOT/'.runtime/pip-cache'),'-c',str(ROOT/'requirements-windows.lock.txt')]
    if force:
        common.append('--force-reinstall')
    for index,requirements in [('https://download.pytorch.org/whl/cpu','requirements-torch.txt'),
                               ('https://pypi.org/simple','requirements.txt')]:
        result=pip_command(executable,[*common,'--index-url',index,'-r',str(ROOT/requirements)])
        if result.returncode:
            raise SetupError('Не удалось скачать или установить компоненты. '+failure_hint(result.stderr or result.stdout)
                             +' Завершённые загрузки сохраняются в кэше. Подробности: .runtime/setup.log.')


@contextmanager
def environment_lock():
    path=ROOT/'.runtime/environment.lock'
    with path.open('a+b') as stream:
        if path.stat().st_size==0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            raise SetupError('Среда уже готовится другим запуском. Дождитесь его завершения.') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt':
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def prepare(pip_only=False):
    (ROOT/'.runtime').mkdir(parents=True,exist_ok=True)
    print('Проверяю Python, pip и компоненты программы…',flush=True)
    with environment_lock():
        base=Path(sys._base_executable)
        if not python_info(base):
            raise SetupError('Нужен Python 3.12 x64 с tkinter, venv и ensurepip.')
        executable=ROOT/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        info=python_info(executable)
        if not info or Path(info['prefix']).resolve()!=(ROOT/'.venv').resolve() or info['prefix']==info['base_prefix']:
            executable=create_environment(base)
        try:
            pip=ensure_pip(executable)
        except SetupError:
            executable=create_environment(base)
            pip=ensure_pip(executable)
        if not pip_only and not inspect_environment(executable):
            install_dependencies(executable)
            if not inspect_environment(executable):
                # Imported binaries or unrelated conflicting packages can survive a regular install.
                executable=create_environment(base)
                pip=ensure_pip(executable)
                install_dependencies(executable)
                if not inspect_environment(executable):
                    raise SetupError('Проверка среды после повторной установки не пройдена. Подробности: .runtime/setup.log.')
        integrity=pip_command(executable,['check'],60)
        if integrity.returncode:
            raise SetupError('pip обнаружил несовместимые зависимости. Подробности: .runtime/setup.log.')
        report={'ready':True,'python':str(executable),'python_version':sys.version.split()[0],
                'pip':pip,'pip_check':True,'mode':'pip-only' if pip_only else 'full',
                'checked_at_utc':datetime.now(timezone.utc).isoformat()}
        target=ROOT/'.runtime/last_setup.json'
        temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        os.replace(temp,target)
        print('Среда готова. Python, pip и зависимости проверены.',flush=True)
        return report


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pip-only',action='store_true',help='подготовить Python/venv/pip без ML-библиотек; диагностика')
    args=parser.parse_args()
    try:
        prepare(args.pip_only)
    except (SetupError,OSError) as error:
        message='СМ7: '+(failure_hint(error) if isinstance(error,OSError) else str(error))
        try:
            with (ROOT/'.runtime/setup.log').open('a',encoding='utf-8') as stream: stream.write('\nERROR '+message+'\n'+repr(error)+'\n')
        except OSError: pass
        print(message,file=sys.stderr)
        raise SystemExit(1)
