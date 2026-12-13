"""probeguard.attacks: see docs/BRIEF.md section 8.

Importing this package outside the hardened sandbox or a Kaggle session raises
(see ``probeguard.isolation``).
"""

from probeguard.isolation import require_isolated

require_isolated("probeguard.attacks")
