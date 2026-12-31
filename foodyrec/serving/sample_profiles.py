"""Sample profiles for the demo: real profiles whose train history has a clear theme.

Chosen only from venue names in the train history, never from how well a model does on them.
"""
THEMES = {
    'Hay uống trà sữa': ('trà sữa', 'milk tea', 'toco', 'koi', 'gong cha', 'phúc long'),
    'Hay đi cà phê': ('cafe', 'coffee', 'cà phê'),
    'Mê lẩu nướng': ('lẩu', 'nướng', 'bbq', 'buffet'),
    'Hay ăn bún, phở, mì': ('bún', 'phở', 'hủ tiếu', 'mì ', 'bánh canh'),
}


def sample_profiles(names, train_history, least=5, sizes=(6, 15)):
    """[{label, user, matches}]: for each theme, the profile with the largest share of matching venues.

    names: item index -> venue name. train_history: user -> train items. Ties: more matches, then lower index.
    """
    lowered = [(n or '').lower() for n in names]
    found, used = [], set()
    for label, words in THEMES.items():
        hits = {i for i, name in enumerate(lowered) if any(w in name for w in words)}
        best = max(((len(hits & set(items)) / len(items), len(hits & set(items)), -user)
                    for user, items in train_history.items()
                    if sizes[0] <= len(items) <= sizes[1] and user not in used and len(hits & set(items)) >= least), default=None)
        if best:
            user = -best[2]
            used.add(user)
            found.append({'label': label, 'user': user, 'matches': sorted(hits & set(train_history[user]))})
    return found
