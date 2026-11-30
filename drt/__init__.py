# -*- coding: utf-8 -*-
"""drt — moteurs DRT de l'application, derrière la façade ``drt/engine.py``.

* ``drt/engine_bayes.py`` autour du clone identifié de bayes_drt2 (``drt/bayes_drt2``) ;
* ``drt/engine_hybdrt.py`` autour de hybrid-drt, copié dans ``drt/third_party`` (paquets
  ``hybdrt`` et ``mitlef``, provenance et patchs : ``drt/PROVENANCE.md``).

``drt/third_party`` est ajouté ICI au ``sys.path`` (une fois, en tête) plutôt que de réécrire
les imports absolus du code tiers (``from hybdrt…``, ``import mitlef``) : la copie reste
identique à l'amont. Ce dossier n'a volontairement pas de ``__init__.py`` — sinon chaque module
existerait sous deux noms (``hybdrt`` et ``drt.third_party.hybdrt``), chargé deux fois.
"""

import os as _os
import sys as _sys

THIRD_PARTY_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "third_party")
if THIRD_PARTY_DIR not in _sys.path:
    _sys.path.insert(0, THIRD_PARTY_DIR)
