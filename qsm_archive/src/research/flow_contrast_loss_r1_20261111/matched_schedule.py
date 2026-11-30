"""Counter-based balanced draws; source shapes cannot shift later random draws."""
import hashlib
import random


def seed_for(seed,step,purpose):
    return int.from_bytes(hashlib.sha256(f'freeform-training:{seed}:{step}:{purpose}'.encode()).digest()[:8],'little')%(2**63-1)


def schedule(seed,updates,legacy_cases,paired_keys):
    assert updates>0 and updates%4==0 and legacy_cases and paired_keys
    assert len(set(legacy_cases))==len(legacy_cases) and len(set(paired_keys))==len(paired_keys)
    rows=[]
    for step in range(updates):
        block,within=divmod(step,4)
        synthetic_slot=random.Random(seed_for(seed,block,'replacement_slot')).randrange(4)
        legacy=random.Random(seed_for(seed,step,'legacy_case')).choice(legacy_cases)
        pair=random.Random(seed_for(seed,step,'source_pair')).choice(paired_keys)
        # Two source-data arms share pair, bridge noise, time and orientation.
        # Replay also uses the same counter for a common real-data slot even
        # though its substituted slots have a different volume shape.
        rows.append(dict(step=step,synthetic_slot=within==synthetic_slot,legacy_case=legacy,paired_key=pair,
                         latent_seed=seed_for(seed,step,'latent'),time_seed=seed_for(seed,step,'time'),
                         orientation_seed=seed_for(seed,step,'orientation')))
    assert sum(r['synthetic_slot'] for r in rows)==updates//4
    return rows
