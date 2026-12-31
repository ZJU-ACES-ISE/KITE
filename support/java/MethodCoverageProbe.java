import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.jacoco.core.analysis.Analyzer;
import org.jacoco.core.analysis.CoverageBuilder;
import org.jacoco.core.analysis.IClassCoverage;
import org.jacoco.core.analysis.ICounter;
import org.jacoco.core.analysis.ILine;
import org.jacoco.core.analysis.IMethodCoverage;
import org.jacoco.core.tools.ExecFileLoader;
import org.objectweb.asm.Type;

public class MethodCoverageProbe {
    public static void main(String[] args) throws Exception {
        Map<String, String> options = parseArgs(args);
        File execFile = requiredFile(options, "exec-file");
        File classDir = requiredFile(options, "class-dir");
        String targetClass = required(options, "target-class");
        String targetMethod = options.getOrDefault("target-method", "");
        String targetSource = options.getOrDefault("target-source-file", "").replace('\\', '/');
        String targetParams = options.getOrDefault("target-method-params", "");
        boolean paramsKnown = "true".equals(options.get("target-params-known"));
        int targetStart = parseInt(options.get("target-start-line"));
        int targetEnd = parseInt(options.get("target-end-line"));
        File outputFile = requiredFile(options, "output");

        ExecFileLoader loader = new ExecFileLoader();
        loader.load(execFile);
        CoverageBuilder builder = new CoverageBuilder();
        Analyzer analyzer = new Analyzer(loader.getExecutionDataStore(), builder);
        analyzer.analyzeAll(classDir);

        Map<String, Object> payload = new LinkedHashMap<String, Object>();
        payload.put("status", "missing");
        payload.put("target_method_executable_line_total", 0);
        payload.put("target_method_executable_line_covered", 0);
        payload.put("target_method_executable_line_coverage", 0.0);
        payload.put("target_method_branch_site_total", 0);
        payload.put("target_method_branch_site_covered", 0);
        payload.put("target_method_branch_site_coverage", 0.0);
        payload.put("target_method_instruction_total", 0);
        payload.put("target_method_instruction_covered", 0);
        payload.put("target_method_instruction_coverage", 0.0);
        payload.put("target_method_complexity_total", 0);
        payload.put("target_method_complexity_covered", 0);
        payload.put("target_method_complexity_coverage", 0.0);
        payload.put("target_class", targetClass);
        payload.put("target_method_name", targetMethod);
        payload.put("target_start_line", targetStart);
        payload.put("target_end_line", targetEnd);

        payload.put("target_source_file", targetSource);
        payload.put("target_method_params", targetParams);
        payload.put("target_resolution_policy", "source_file_signature_and_line_span");
        List<Map<String, Object>> candidates = new ArrayList<Map<String, Object>>();
        List<String> candidateClasses = new ArrayList<String>();
        IMethodCoverage best = null;
        IClassCoverage bestClass = null;
        int bestScore = Integer.MIN_VALUE;
        boolean ambiguous = false;
        for (IClassCoverage cc : builder.getClasses()) {
            if (!classMatchesSource(cc, targetClass, targetSource)) {
                continue;
            }
            candidateClasses.add(cc.getName().replace('/', '.'));
            for (IMethodCoverage mc : cc.getMethods()) {
                Map<String, Object> item = summarizeMethod(mc);
                item.put("class_name", cc.getName().replace('/', '.'));
                int score = scoreMethod(mc, targetMethod, targetParams, paramsKnown, targetStart, targetEnd);
                if (score != Integer.MIN_VALUE && classMatchesName(cc, targetClass)) {
                    score += 10000;
                }
                item.put("score", score);
                item.put("eligible", score != Integer.MIN_VALUE);
                candidates.add(item);
                if (score == Integer.MIN_VALUE) {
                    continue;
                }
                if (score > bestScore) {
                    best = mc;
                    bestClass = cc;
                    bestScore = score;
                    ambiguous = false;
                } else if (score == bestScore) {
                    ambiguous = true;
                }
            }
        }
        payload.put("candidate_classes", candidateClasses);
        payload.put("class_method_candidates", candidates);
        if (candidateClasses.isEmpty()) {
            payload.put("status", "class_not_found");
        } else if (best == null) {
            payload.put("status", "method_not_found");
        } else if (ambiguous) {
            payload.put("status", "ambiguous_method");
        } else if (bestClass.isNoMatch()) {
            payload.put("status", "execution_data_mismatch");
            payload.put("matched_class_name", bestClass.getName().replace('/', '.'));
        } else {
            fillCoverage(payload, best);
            payload.put("status", "measured");
            payload.put("matched_class_name", bestClass.getName().replace('/', '.'));
            payload.put("matched_method_name", best.getName());
            payload.put("matched_method_desc", best.getDesc());
            payload.put("matched_method_signature", best.getSignature() == null ? "" : best.getSignature());
            payload.put("matched_method_first_line", best.getFirstLine());
            payload.put("matched_method_last_line", best.getLastLine());
            payload.put("match_score", bestScore);
        }

        outputFile.getParentFile().mkdirs();
        FileWriter writer = new FileWriter(outputFile);
        writer.write(toJson(payload));
        writer.close();
    }

    private static boolean classMatchesSource(IClassCoverage cc, String targetClass, String targetSource) {
        if (!targetSource.isEmpty()) {
            String sourceName = cc.getSourceFileName();
            if (sourceName == null || sourceName.isEmpty()) {
                return false;
            }
            String sourcePath = cc.getPackageName().isEmpty() ? sourceName : cc.getPackageName() + "/" + sourceName;
            return targetSource.equals(sourcePath) || targetSource.endsWith("/" + sourcePath);
        }
        String className = cc.getName().replace('/', '.');
        return className.equals(targetClass) || className.replace('$', '.').equals(targetClass)
            || className.startsWith(targetClass + "$");
    }

    private static boolean classMatchesName(IClassCoverage cc, String targetClass) {
        String className = cc.getName().replace('/', '.');
        return className.equals(targetClass) || className.replace('$', '.').equals(targetClass);
    }

    private static String simpleType(String value) {
        String normalized = value.trim().replace('$', '.');
        return normalized.substring(normalized.lastIndexOf('.') + 1);
    }

    private static boolean paramsMatch(IMethodCoverage mc, String targetParams) {
        String[] requested = targetParams.isEmpty() ? new String[0] : targetParams.split(",", -1);
        Type[] actual = Type.getArgumentTypes(mc.getDesc());
        if (requested.length != actual.length) {
            return false;
        }
        for (int i = 0; i < requested.length; i++) {
            String wanted = simpleType(requested[i]);
            String found = simpleType(actual[i].getClassName());
            // Source type variables erase to their bounds; the source span must
            // still identify a unique declaration before reporting a result.
            if (!wanted.equals(found) && !wanted.matches("[A-Z](\\[\\])*")) {
                return false;
            }
        }
        return true;
    }

    private static int scoreMethod(IMethodCoverage mc, String targetMethod, String targetParams,
                                   boolean paramsKnown, int targetStart, int targetEnd) {
        if (targetMethod.isEmpty() || !targetMethod.equals(mc.getName())
                || mc.getInstructionCounter().getTotalCount() <= 0
                || (paramsKnown && !paramsMatch(mc, targetParams))) {
            return Integer.MIN_VALUE;
        }
        int score = 0;
        int first = mc.getFirstLine();
        int last = mc.getLastLine();
        boolean exact = targetStart > 0 && targetEnd >= targetStart && first == targetStart && last == targetEnd;
        boolean overlap = targetStart > 0 && targetEnd >= targetStart && first > 0 && last >= first && !(first > targetEnd || targetStart > last);
        if (targetStart > 0 && targetEnd >= targetStart && !overlap) {
            return Integer.MIN_VALUE;
        }
        if (exact) {
            score += 200;
        }
        if (overlap) {
            score += 100;
        }
        if (targetStart > 0 && targetEnd >= targetStart && first > 0 && last >= first) {
            score -= Math.abs(first - targetStart) + Math.abs(last - targetEnd);
        }
        return score;
    }

    private static Map<String, Object> summarizeMethod(IMethodCoverage mc) {
        Map<String, Object> map = new LinkedHashMap<String, Object>();
        map.put("name", mc.getName());
        map.put("desc", mc.getDesc());
        map.put("signature", mc.getSignature() == null ? "" : mc.getSignature());
        map.put("first_line", mc.getFirstLine());
        map.put("last_line", mc.getLastLine());
        map.put("instruction_total", mc.getInstructionCounter().getTotalCount());
        map.put("instruction_covered", mc.getInstructionCounter().getCoveredCount());
        map.put("line_total", mc.getLineCounter().getTotalCount());
        map.put("line_covered", mc.getLineCounter().getCoveredCount());
        map.put("branch_total", mc.getBranchCounter().getTotalCount());
        map.put("branch_covered", mc.getBranchCounter().getCoveredCount());
        return map;
    }

    private static void fillCoverage(Map<String, Object> payload, IMethodCoverage mc) {
        putCounter(payload, "target_method_executable_line", mc.getLineCounter());
        putCounter(payload, "target_method_branch_site", mc.getBranchCounter());
        putCounter(payload, "target_method_instruction", mc.getInstructionCounter());
        putCounter(payload, "target_method_complexity", mc.getComplexityCounter());
        List<Map<String, Object>> lineDetails = collectLineDetails(mc);
        payload.put("line_details", lineDetails);
        payload.put("covered_line_numbers", collectCoveredLineNumbers(lineDetails));
        payload.put("covered_branch_line_numbers", collectCoveredBranchLineNumbers(lineDetails));
    }

    private static void putCounter(Map<String, Object> payload, String prefix, ICounter counter) {
        int total = counter.getTotalCount();
        int covered = counter.getCoveredCount();
        payload.put(prefix + "_total", total);
        payload.put(prefix + "_covered", covered);
        double ratio = total > 0 ? ((double) covered) / ((double) total) : 0.0;
        payload.put(prefix + "_coverage", round4(ratio));
    }

    private static List<Map<String, Object>> collectLineDetails(IMethodCoverage mc) {
        List<Map<String, Object>> details = new ArrayList<Map<String, Object>>();
        int first = mc.getFirstLine();
        int last = mc.getLastLine();
        if (first <= 0 || last < first) {
            return details;
        }
        for (int line = first; line <= last; line++) {
            ILine lineCoverage = mc.getLine(line);
            if (lineCoverage == null) {
                continue;
            }
            ICounter instructionCounter = lineCoverage.getInstructionCounter();
            ICounter branchCounter = lineCoverage.getBranchCounter();
            int instructionTotal = instructionCounter.getTotalCount();
            int instructionCovered = instructionCounter.getCoveredCount();
            int branchTotal = branchCounter.getTotalCount();
            int branchCovered = branchCounter.getCoveredCount();
            if (instructionTotal <= 0 && branchTotal <= 0) {
                continue;
            }
            Map<String, Object> item = new LinkedHashMap<String, Object>();
            item.put("line", line);
            item.put("instruction_total", instructionTotal);
            item.put("instruction_covered", instructionCovered);
            item.put("instruction_missed", instructionCounter.getMissedCount());
            item.put("branch_total", branchTotal);
            item.put("branch_covered", branchCovered);
            item.put("branch_missed", branchCounter.getMissedCount());
            item.put("covered", instructionCovered > 0);
            item.put("branch_line_covered", branchTotal > 0 && branchCovered > 0);
            details.add(item);
        }
        return details;
    }

    private static List<Integer> collectCoveredLineNumbers(List<Map<String, Object>> lineDetails) {
        List<Integer> lines = new ArrayList<Integer>();
        for (Map<String, Object> detail : lineDetails) {
            if (Boolean.TRUE.equals(detail.get("covered"))) {
                Object line = detail.get("line");
                if (line instanceof Number) {
                    lines.add(((Number) line).intValue());
                }
            }
        }
        return lines;
    }

    private static List<Integer> collectCoveredBranchLineNumbers(List<Map<String, Object>> lineDetails) {
        List<Integer> lines = new ArrayList<Integer>();
        for (Map<String, Object> detail : lineDetails) {
            if (Boolean.TRUE.equals(detail.get("branch_line_covered"))) {
                Object line = detail.get("line");
                if (line instanceof Number) {
                    lines.add(((Number) line).intValue());
                }
            }
        }
        return lines;
    }

    private static double round4(double value) {
        return Math.round(value * 10000.0d) / 10000.0d;
    }

    private static Map<String, String> parseArgs(String[] args) {
        Map<String, String> options = new LinkedHashMap<String, String>();
        for (int i = 0; i < args.length; i++) {
            String key = args[i];
            if (!key.startsWith("--")) {
                continue;
            }
            String name = key.substring(2);
            String value = "";
            if (i + 1 < args.length) {
                value = args[++i];
            }
            options.put(name, value);
        }
        return options;
    }

    private static String required(Map<String, String> options, String key) {
        String value = options.get(key);
        if (value == null || value.isEmpty()) {
            throw new IllegalArgumentException("missing --" + key);
        }
        return value;
    }

    private static File requiredFile(Map<String, String> options, String key) {
        return new File(required(options, key));
    }

    private static int parseInt(String value) {
        try {
            return Integer.parseInt(value == null ? "0" : value);
        } catch (Exception ignored) {
            return 0;
        }
    }

    private static String toJson(Object value) {
        if (value == null) {
            return "null";
        }
        if (value instanceof String) {
            return quote((String) value);
        }
        if (value instanceof Number || value instanceof Boolean) {
            return String.valueOf(value);
        }
        if (value instanceof Map) {
            StringBuilder sb = new StringBuilder();
            sb.append('{');
            boolean first = true;
            for (Object entryObj : ((Map<?, ?>) value).entrySet()) {
                Map.Entry<?, ?> entry = (Map.Entry<?, ?>) entryObj;
                if (!first) {
                    sb.append(',');
                }
                first = false;
                sb.append(quote(String.valueOf(entry.getKey())));
                sb.append(':');
                sb.append(toJson(entry.getValue()));
            }
            sb.append('}');
            return sb.toString();
        }
        if (value instanceof Collection) {
            StringBuilder sb = new StringBuilder();
            sb.append('[');
            boolean first = true;
            for (Object item : (Collection<?>) value) {
                if (!first) {
                    sb.append(',');
                }
                first = false;
                sb.append(toJson(item));
            }
            sb.append(']');
            return sb.toString();
        }
        return quote(String.valueOf(value));
    }

    private static String quote(String value) {
        StringBuilder sb = new StringBuilder();
        sb.append('"');
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            switch (ch) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (ch < 0x20) {
                        sb.append(String.format("\\u%04x", (int) ch));
                    } else {
                        sb.append(ch);
                    }
            }
        }
        sb.append('"');
        return sb.toString();
    }
}
