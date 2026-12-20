import sys

if "--lab" in sys.argv:
    sys.argv.remove("--lab")
    from .gui import main
else:
    from .studio.app import main

raise SystemExit(main())
