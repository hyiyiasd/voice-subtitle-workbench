"""Repair local paths after moving this portable workspace (keeps backups)."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--old-runtime", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    runtime = root / "dist/voice-subtitle-translator/data/runtime/index-tts"
    replacements = [(args.old_root, str(root)), (args.old_runtime, str(runtime))]
    backup = root / ".local/relocation-backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
    changed: list[str] = []

    def replace(value: str) -> str:
        for old, new in replacements:
            value = value.replace(old, new).replace(old.replace("\\", "/"), new.replace("\\", "/"))
        return value

    def transform(value):
        if isinstance(value, str):
            return replace(value)
        if isinstance(value, list):
            return [transform(item) for item in value]
        if isinstance(value, dict):
            return {key: transform(item) for key, item in value.items()}
        return value

    def save_backup(path: Path) -> None:
        target = backup / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        changed.append(str(path.relative_to(root)))

    def update_text(path: Path) -> None:
        try:
            original = path.read_text(encoding="utf-8-sig")
        except (UnicodeError, OSError):
            return
        if path.suffix == ".json":
            try:
                data = json.loads(original)
            except ValueError:
                return
            updated = transform(data)
            if updated == data:
                return
            result = json.dumps(updated, ensure_ascii=False, indent=2) + "\n"
        else:
            result = replace(original)
            if result == original:
                return
        save_backup(path)
        path.write_text(result, encoding="utf-8")

    def update_database(path: Path) -> None:
        connection = sqlite3.connect(path)
        try:
            if connection.execute("PRAGMA application_id").fetchone()[0] != 0x56535450:
                return
            updates = []
            tables = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            for (table,) in tables:
                quoted_table = '"' + table.replace('"', '""') + '"'
                columns = connection.execute(f"PRAGMA table_info({quoted_table})").fetchall()
                for column in columns:
                    if "TEXT" not in column[2].upper():
                        continue
                    quoted_column = '"' + column[1].replace('"', '""') + '"'
                    for rowid, value in connection.execute(
                        f"SELECT rowid, {quoted_column} FROM {quoted_table} "
                        f"WHERE {quoted_column} IS NOT NULL"
                    ).fetchall():
                        try:
                            decoded = json.loads(value)
                        except (ValueError, TypeError):
                            result = replace(value)
                        else:
                            updated = transform(decoded)
                            result = (
                                json.dumps(updated, ensure_ascii=False)
                                if updated != decoded else value
                            )
                        if result != value:
                            updates.append((quoted_table, quoted_column, result, rowid))
            if updates:
                save_backup(path)
                with connection:
                    for table, column, value, rowid in updates:
                        connection.execute(
                            f"UPDATE {table} SET {column}=? WHERE rowid=?", (value, rowid)
                        )
            assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok", path
        finally:
            connection.close()

    for data in (root / ".local", root / "dist/voice-subtitle-translator/data"):
        for name in ("config", "state", "projects", "cache/dubbing", "dubbing-drafts"):
            directory = data / name
            if not directory.exists():
                continue
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix == ".json":
                    update_text(path)
                elif path.is_file() and path.suffix in (".sqlite3", ".vstproj"):
                    update_database(path)
    update_text(runtime / "deployment.json")
    for environment in (root / ".venv", runtime / ".venv"):
        update_text(environment / "pyvenv.cfg")
        for path in (environment / "Scripts").glob("*"):
            if path.is_file() and path.suffix.lower() in (".ps1", ".bat", ".cmd", ".py", ".sh", ""):
                update_text(path)
        for pattern in ("*.pth", "*.dist-info/direct_url.json"):
            for path in (environment / "Lib/site-packages").glob(pattern):
                update_text(path)
    backup.mkdir(parents=True, exist_ok=True)
    (backup / "report.json").write_text(json.dumps({
        "root": str(root), "runtime": str(runtime), "changed_files": changed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"updated_files": len(changed), "backup": str(backup)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
