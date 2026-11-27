"""Desktop-only entry policy; no browser token bootstrap or static file mount."""


def browser_route_status(path):
    """Deny former browser entry points before routing or file resolution."""
    if path == '/access-token':
        return 403
    if path in {'/', '/favicon.ico', '/assets'} or path.startswith('/assets/'):
        return 404
    return None
