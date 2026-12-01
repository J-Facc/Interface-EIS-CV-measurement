"""Version de l'application et du schéma d'archive (source unique)."""

#: Version de l'application (affichée, écrite dans les archives et les rapports).
APP_VERSION = "3.0.0"

#: Version du schéma de l'archive .zip rechargeable (exports/archive.py). v4 : moteur DRT, table des
#: pics, indicateurs Lin-KK et calculs optionnels (PFRT, dual fit, recoupement) dans analysis.json,
#: plus leurs CSV lisibles hors de l'application.
ARCHIVE_SCHEMA_VERSION = 4
#: Versions que l'application sait RELIRE (une archive v3 se relit : les données v4 y sont absentes).
READABLE_ARCHIVE_SCHEMAS = (3, 4)
