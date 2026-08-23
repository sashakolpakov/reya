.. list-table::
   :header-rows: 1

   * - pair
     - panel stratum
     - outcome
     - E median
     - PCK@.10
     - edge median
     - first failed stage
   * - wolf0->wolf1
     - clean_closed_genus_zero
     - completed
     - 0.0201
     - 0.9784
     - 0.0465
     - none
   * - wolf0->wolf2
     - clean_closed_genus_zero_hard_alignment
     - completed
     - 0.0397
     - 0.8930
     - 0.0993
     - none
   * - SHREC 5->6
     - positive_genus_compression_disc_surgery
     - rejected
     - --
     - --
     - --
     - source topology repair (compress_handles unsupported)
   * - SCAPE 000->001
     - vertex_link_or_nonmanifold_surgery
     - rejected
     - --
     - --
     - --
     - source topology repair (normalize_vertex_links unsupported)
   * - cat0->cat1
     - boundary_surgery
     - rejected
     - --
     - --
     - --
     - source uniformization (FLASH rejected both initializers)

Source: ``docs/_data/full_reya_smoke_v1.json`` (SHA-256 prefix ``32f03744c255``).
