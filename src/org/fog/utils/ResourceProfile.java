package org.fog.utils;

import java.util.Random;

/**
 * Resource profiles for fog infrastructure nodes (Table 8 — experiment devices).
 * FCL fog nodes use heterogeneous ranges; Cloud, Gateway values are fixed.
 */
public final class ResourceProfile {

    public static final long CLOUD_MIPS = 44800;
    public static final int CLOUD_RAM = 40000;
    public static final long CLOUD_UP_BW = 100;
    public static final long CLOUD_DOWN_BW = 10000;
    public static final double CLOUD_BUSY_POWER = 16 * 103;
    public static final double CLOUD_IDLE_POWER = 16 * 83.25;

    public static final long FCL_MIPS_MIN = 4800;
    public static final long FCL_MIPS_MAX = 10000;
    public static final int FCL_RAM_MIN = 4000;
    public static final int FCL_RAM_MAX = 20000;
    public static final long FCL_BW_MIN = 10000;
    public static final long FCL_BW_MAX = 15000;
    public static final double FCL_CLOUD_LATENCY_MIN_MS = 50.0;
    public static final double FCL_CLOUD_LATENCY_MAX_MS = 100.0;
    public static final double FCL_BUSY_POWER = 107.339;
    public static final double FCL_IDLE_POWER = 83.4333;

    public static final long GATEWAY_MIPS = 500;
    public static final int GATEWAY_RAM = 1000;
    public static final long GATEWAY_BW = 10000;
    public static final double GATEWAY_UPLINK_LATENCY_MIN_MS = 2.0;
    public static final double GATEWAY_UPLINK_LATENCY_MAX_MS = 5.0;
    public static final double GATEWAY_BUSY_POWER = 87.53;
    public static final double GATEWAY_IDLE_POWER = 82.44;

    public static final double MOBILE_UPLINK_LATENCY_MS = 2.0;
    public static final long MOBILE_MIPS = 200;
    public static final int MOBILE_RAM = 2048;

    private static final Random RNG = new Random(42);

    private ResourceProfile() {
    }

    public static FclResources fclResourcesForNode(int index, int totalNodes) {
        long mips = randomInRange(FCL_MIPS_MIN, FCL_MIPS_MAX, index, totalNodes, 0);
        int ram = (int) randomInRange(FCL_RAM_MIN, FCL_RAM_MAX, index, totalNodes, 1);
        long upBw = randomInRange(FCL_BW_MIN, FCL_BW_MAX, index, totalNodes, 2);
        long downBw = randomInRange(FCL_BW_MIN, FCL_BW_MAX, index, totalNodes, 3);
        return new FclResources(mips, ram, upBw, downBw);
    }

    public static double fclCloudLatencyForNode(int index, int totalNodes) {
        return randomInRangeDouble(FCL_CLOUD_LATENCY_MIN_MS, FCL_CLOUD_LATENCY_MAX_MS, index, totalNodes, 4);
    }

    public static double gatewayLatencyForNode(int index, int totalNodes) {
        return randomInRangeDouble(GATEWAY_UPLINK_LATENCY_MIN_MS, GATEWAY_UPLINK_LATENCY_MAX_MS, index, totalNodes, 5);
    }

    private static long randomInRange(long min, long max, int index, int total, int salt) {
        if (total <= 1) {
            return min + (max - min) / 2;
        }
        double fraction = fractionForNode(index, total, salt);
        return min + (long) (fraction * (max - min + 1));
    }

    private static double randomInRangeDouble(double min, double max, int index, int total, int salt) {
        if (total <= 1) {
            return (min + max) / 2.0;
        }
        double fraction = fractionForNode(index, total, salt);
        return min + fraction * (max - min);
    }

    /**
     * Stratified sampling: each node index maps to its own band across [0, 1],
     * with a small per-attribute jitter so CPU/RAM/BW differ but still cover the full range.
     */
    private static double fractionForNode(int index, int total, int salt) {
        double stratumWidth = 1.0 / total;
        double stratumCenter = (index + 0.5) / total;
        RNG.setSeed(42L + index * 997L + salt * 7919L);
        double jitter = (RNG.nextDouble() - 0.5) * stratumWidth * 0.9;
        double fraction = stratumCenter + jitter;
        return Math.max(0.0, Math.min(1.0, fraction));
    }

    public static final class FclResources {
        public final long mips;
        public final int ram;
        public final long upBw;
        public final long downBw;

        public FclResources(long mips, int ram, long upBw, long downBw) {
            this.mips = mips;
            this.ram = ram;
            this.upBw = upBw;
            this.downBw = downBw;
        }
    }
}
