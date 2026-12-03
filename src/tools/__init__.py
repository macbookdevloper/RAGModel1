from tools import ivdr, ivdr_code, mdr, mdr_code

MODULES = {"mdr": mdr, "ivdr": ivdr, "mdr_code": mdr_code, "ivdr_code": ivdr_code}
TOOLS = [definition for module in MODULES.values() for definition in module.TOOLS]
FUNCTIONS = {name: function for module in MODULES.values() for name, function in module.FUNCTIONS.items()}


def tools_for(domains):
    return [definition for domain in domains for definition in MODULES[domain].TOOLS]
