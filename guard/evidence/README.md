# Guard — matched simulation data
Run python check.py in this directory using Python 3.10 or newer. It reads only the CSVs and uses the standard library. This archive reproduces the statistics from per-flight counts. The flight simulator, policy checkpoints and physics logs are separate.

## Scope
Six adapters from five policy families. NavRL Python and NavRL 3D share weights. Earlier outcomes informed the choice of adapters. The primary panel includes 48 eight-drone development settings. The additional test fixes the configuration and changes starts on four familiar layouts. No physical flight is implied. The DRL-Nav adapter can use static route guidance. Guard receives no global obstacle map and performs no inter-drone messaging. Peer observations ignore occlusion.

## Tables
* paired.csv — 240 rows, each a matched Base / Filter / Guard triple. The 720 flights use the same simulator protocol. Each row fixes swarm size, adapter, layout, start seed and scene digest.
* Guard-table.csv — safe arrivals in percent. Differences use unrounded rates and are in percentage points. Each mean is within one swarm size. Layout sets differ with size.
* new-starts.csv — 48 rows of six conditions at eight drones. Two new seeds on four familiar layouts across six adapters give 288 flights. no_history clears the evidence grid before every scan. no_range_check disables the latest-return test. no_braking removes terminal braking. The comparisons remove one component at a time.
* contacts.csv — drone counts on new starts. Contact types can overlap. Reaching the goal after contact is possible.
* contrasts.csv and by-group.csv — Guard minus each reference. Wins, ties and losses count matched settings. lo_pp and hi_pp are descriptive 95% percentile intervals from resampling layouts with replacement. Every draw keeps the complete set of adapters and starts together. The check enumerates the exact distribution by convolution. drop_min and drop_max omit one layout at a time. Few layouts limit precision.

## Endpoint
Each integer outcome in paired.csv and new-starts.csv counts drones holding within 0.30 m of the goal for 0.50 s without peer, obstacle or room contact anywhere in the 60 s episode. Divide by the number of drones in that flight. A matched comparison uses two flight fractions. Drones in one flight are not independent observations.
