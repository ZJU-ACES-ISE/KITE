public final class Bounds {
    public static int clamp(int value, int lower, int upper) {
        if (lower > upper) {
            throw new IllegalArgumentException("Invalid interval");
        }
        if (value < lower) {
            return lower;
        }
        if (value > upper) {
            return upper;
        }
        return value;
    }
}
