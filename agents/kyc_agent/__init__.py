"""KYC due-diligence agent for the fictional Northwind Bank.

ADK finds the agent in two ways: `adk web` imports `kyc_agent.agent`; `adk eval` imports this
file as a package called "agent" and then asks for `agent.agent` or `agent.root_agent`. Both
names are provided lazily, so importing the tools (tests) does not need KYC_MODEL or ADK's
model setup.
"""

import importlib


def __getattr__(name: str):
    if name == "agent":
        return importlib.import_module(".agent", __name__)
    if name == "root_agent":
        return importlib.import_module(".agent", __name__).root_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
