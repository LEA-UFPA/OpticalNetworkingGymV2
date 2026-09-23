from __future__ import annotations

r"""
drive_sync.py
=============
Utilitário para detecção e sincronização automática de pastas de resultados
de simulação com o Google Drive (unidade G:\Meu Drive\results).
"""

import os
import shutil
from pathlib import Path
from typing import Optional


# Candidatos padrão para a pasta do Google Drive no Windows
DEFAULT_DRIVE_CANDIDATES = [
    Path(r"G:\Meu Drive\results"),
    Path(r"G:\My Drive\results"),
    Path(r"G:\results"),
]


def get_drive_results_dir(custom_path: Optional[Path | str] = None) -> Optional[Path]:
    """
    Identifica o diretório de destino no Google Drive.
    
    1. Se `custom_path` for fornecido, usa-o.
    2. Se a variável de ambiente `GDRIVE_RESULTS_DIR` estiver definida, usa-a.
    3. Caso contrário, verifica a unidade G: e candidatos padrão.
    """
    if custom_path is not None:
        p = Path(custom_path)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception as err:
            print(f"[Drive Sync] Aviso: Erro ao acessar caminho customizado '{p}': {err}")
            return None

    env_path = os.getenv("GDRIVE_RESULTS_DIR")
    if env_path:
        p = Path(env_path)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception as err:
            print(f"[Drive Sync] Aviso: Erro ao acessar caminho da env GDRIVE_RESULTS_DIR '{p}': {err}")
            return None

    # Verificar candidatos padrão na unidade G:
    for candidate in DEFAULT_DRIVE_CANDIDATES:
        parent = candidate.parent
        if parent.exists() and parent.is_dir():
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                return candidate
            except Exception as err:
                print(f"[Drive Sync] Aviso: Falha ao criar/acessar '{candidate}': {err}")

    return None


def sync_results_to_drive(
    local_sim_dir: Path | str,
    drive_dest_dir: Optional[Path | str] = None,
    verbose: bool = True,
) -> Optional[Path]:
    """
    Copia recursivamente o diretório da simulação (com CSVs, TXT de parâmetros e plots)
    para a pasta 'results' no Google Drive.

    Retorna o caminho do diretório copiado no Google Drive em caso de sucesso, ou None se falhar.
    """
    local_path = Path(local_sim_dir).resolve()
    if not local_path.exists() or not local_path.is_dir():
        if verbose:
            print(f"[Drive Sync] Aviso: Diretório local não encontrado para sincronização: {local_path}")
        return None

    target_root = get_drive_results_dir(drive_dest_dir)
    if target_root is None:
        if verbose:
            print("[Drive Sync] Aviso: Unidade G:\\ ou pasta do Google Drive não detectada. Pulando upload.")
        return None

    dest_folder = target_root / local_path.name

    try:
        shutil.copytree(local_path, dest_folder, dirs_exist_ok=True)
        if verbose:
            print("=" * 75)
            print("  [DRIVE SYNC] RESULTADOS SINCRONIZADOS COM O GOOGLE DRIVE")
            print("=" * 75)
            print(f"  Origem (Local) : {local_path}")
            print(f"  Destino (Drive): {dest_folder}")
            print("=" * 75)
        return dest_folder
    except Exception as err:
        if verbose:
            print(f"[Drive Sync] Erro ao copiar arquivos para o Drive: {err}")
        return None
