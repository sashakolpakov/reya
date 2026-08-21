.. list-table::
   :header-rows: 1

   * - family
     - backend
     - certified
     - accepted values
     - rejection classes
   * - resolution
     - FLASH
     - 4/4
     - 1, 2, 3, 4
     - none
   * - resolution
     - CMCF
     - 3/4
     - 2, 3, 4
     - cmcf_convergence
   * - elongation
     - FLASH
     - 3/5
     - 1, 2, 4
     - flash_all_anchors
   * - elongation
     - CMCF
     - 2/5
     - 1, 2
     - cmcf_convergence
   * - neck
     - FLASH
     - 5/5
     - 1, 0.5, 0.25, 0.125, 0.0625
     - none
   * - neck
     - CMCF
     - 1/5
     - 1
     - cmcf_convergence
   * - sampling
     - FLASH
     - 5/5
     - 0, 0.5, 0.8, 0.95, 0.99
     - none
   * - sampling
     - CMCF
     - 2/5
     - 0, 0.5
     - cmcf_convergence
   * - sliver
     - FLASH
     - 6/6
     - 1, 0.3, 0.1, 0.03, 0.01, 0.003
     - none
   * - sliver
     - CMCF
     - 6/6
     - 1, 0.3, 0.1, 0.03, 0.01, 0.003
     - none
   * - hole
     - FLASH
     - 1/4
     - 0.99
     - completion_policy
   * - hole
     - CMCF
     - 1/4
     - 0.99
     - completion_policy
   * - open_control
     - FLASH
     - 0/1
     - none
     - topology_boundary
   * - open_control
     - CMCF
     - 0/1
     - none
     - topology_boundary
   * - nonmanifold_control
     - FLASH
     - 0/1
     - none
     - topology_nonmanifold
   * - nonmanifold_control
     - CMCF
     - 0/1
     - none
     - topology_nonmanifold

Source: ``docs/_data/failure_surface.json`` (SHA-256 prefix ``caf85b894841``).
