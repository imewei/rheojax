.. _gui-menu-reference:

==============
Menu Reference
==============

The menu bar of :class:`rheojax.gui.workspace.window.WorkspaceWindow` has three
menus: **File**, **View** and **Help**. Data import, model and transform
selection, and runs are controls inside the window, not menu items (see
:doc:`workspace_getting_started`).

File Menu
=========

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Action
     - Shortcut
     - Effect
   * - New
     - ``Ctrl+N``
     - Start an empty project
   * - Open...
     - ``Ctrl+O``
     - Open a ``.rheojax`` project
   * - Save
     - ``Ctrl+S``
     - Save the project
   * - Save As...
     - ``Ctrl+Shift+S``
     - Save the project under a new name
   * - Close
     -
     - Close the window
   * - Preferences...
     -
     - Open the preferences dialog. Only the theme setting is applied at present

View Menu
=========

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Action
     - Effect
   * - Log Panel
     - Show or hide the log panel (checkable)
   * - Theme > Light / Dark / System
     - Select the theme; System follows the operating system

Help Menu
=========

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Action
     - Effect
   * - Documentation
     - Open https://rheojax.readthedocs.io in the browser
   * - Tutorials
     - Open the ``examples/`` directory on GitHub in the browser
   * - Keyboard Shortcuts
     - Show the shortcut list
   * - About RheoJAX
     - Show the About dialog
