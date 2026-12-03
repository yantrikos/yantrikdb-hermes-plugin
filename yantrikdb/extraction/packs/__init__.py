"""Per-language packs. Importing this package imports every shipped pack."""
from .base import LanguagePack, SlotPattern, compile_patterns
from .de import DE
from .en import EN
from .fr import FR
from .generic import GENERIC

__all__ = ["LanguagePack", "SlotPattern", "compile_patterns", "DE", "EN", "FR", "GENERIC"]
