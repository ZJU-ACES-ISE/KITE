package com.bugforge.chatunitest;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.github.javaparser.JavaParser;
import com.github.javaparser.ParserConfiguration;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.body.CallableDeclaration;
import com.github.javaparser.ast.body.ClassOrInterfaceDeclaration;
import com.github.javaparser.ast.body.Parameter;
import com.github.javaparser.ast.expr.MethodCallExpr;
import com.github.javaparser.ast.type.Type;
import com.github.javaparser.resolution.declarations.ResolvedMethodDeclaration;
import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.JarTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.JavaParserTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class ChatUniTestContextResolver {
    private static final ObjectMapper MAPPER = new ObjectMapper();

    private ChatUniTestContextResolver() {}

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Expected one request JSON path.");
        }
        Request request = MAPPER.readValue(Path.of(args[0]).toFile(), Request.class);
        Result result = resolve(request);
        MAPPER.writeValue(System.out, result);
    }

    private static Result resolve(Request request) throws Exception {
        CombinedTypeSolver typeSolver = new CombinedTypeSolver();
        typeSolver.add(new ReflectionTypeSolver());
        for (String raw : request.classpathEntries) {
            Path jar = Path.of(raw).toAbsolutePath().normalize();
            if (!Files.isRegularFile(jar) || !jar.toString().endsWith(".jar")) {
                continue;
            }
            try {
                typeSolver.add(new JarTypeSolver(jar));
            } catch (Exception ignored) {
                // Match ChatUniTest Config: an unusable optional jar does not stop parsing.
            }
        }
        for (String raw : request.sourceRoots) {
            Path sourceRoot = Path.of(raw).toAbsolutePath().normalize();
            if (!Files.isDirectory(sourceRoot)) {
                continue;
            }
            try {
                typeSolver.add(new JavaParserTypeSolver(sourceRoot));
            } catch (Exception ignored) {
                // Continue with the remaining source roots, as the original configuration does.
            }
        }

        ParserConfiguration parserConfiguration = new ParserConfiguration()
                .setLanguageLevel(ParserConfiguration.LanguageLevel.BLEEDING_EDGE)
                .setSymbolResolver(new JavaSymbolSolver(typeSolver));
        JavaParser parser = new JavaParser(parserConfiguration);
        CompilationUnit unit = parser.parse(Path.of(request.sourcePath))
                .getResult()
                .orElseThrow(() -> new IllegalArgumentException("chatunitest_target_ast_parse_failed"));

        CallableDeclaration<?> focal = findFocal(unit, request);
        Result result = new Result();
        result.targetSignature = focal.getSignature().asString();
        int[] counters = new int[] {0, 0};
        Map<String, LinkedHashSet<String>> dependencies = collectDependencies(focal, counters);
        for (Map.Entry<String, LinkedHashSet<String>> entry : dependencies.entrySet()) {
            Dependency dependency = new Dependency();
            dependency.className = entry.getKey();
            dependency.methodSignatures.addAll(entry.getValue());
            result.dependentMethods.add(dependency);
        }
        result.dependencyMode = result.dependentMethods.isEmpty() ? "withoutDep" : "withDep";
        result.parameterResolutionFailures = counters[0];
        result.methodResolutionFailures = counters[1];
        ClassOrInterfaceDeclaration focalClass = (ClassOrInterfaceDeclaration) focal.findAncestor(ClassOrInterfaceDeclaration.class).orElse(null);
        if (focalClass != null) {
            for (com.github.javaparser.ast.body.ConstructorDeclaration constructor : focalClass.getConstructors()) {
                Map<String, LinkedHashSet<String>> constructorDependencies = collectDependencies(constructor, counters);
                for (Map.Entry<String, LinkedHashSet<String>> entry : constructorDependencies.entrySet()) {
                    Dependency dependency = new Dependency();
                    dependency.className = entry.getKey();
                    dependency.methodSignatures.addAll(entry.getValue());
                    result.constructorDependencies.add(dependency);
                }
            }
        }
        result.status = "resolved";
        return result;
    }

    @SuppressWarnings({"rawtypes", "unchecked"})
    private static CallableDeclaration<?> findFocal(CompilationUnit unit, Request request) {
        String expectedName = request.targetMethodName == null ? "" : request.targetMethodName;
        String expectedClass = simpleName(request.targetClassName);
        int line = request.targetStartLine;
        List<CallableDeclaration> candidates = unit.findAll(CallableDeclaration.class);
        CallableDeclaration<?> best = null;
        int bestDistance = Integer.MAX_VALUE;
        for (CallableDeclaration candidate : candidates) {
            if (!expectedName.isEmpty() && !candidate.getNameAsString().equals(expectedName)) {
                continue;
            }
            ClassOrInterfaceDeclaration owner = (ClassOrInterfaceDeclaration) candidate.findAncestor(ClassOrInterfaceDeclaration.class).orElse(null);
            if (owner != null && !expectedClass.isEmpty() && !owner.getNameAsString().equals(expectedClass)) {
                continue;
            }
            int start = candidate.getRange().map(range -> range.begin.line).orElse(Integer.MAX_VALUE / 2);
            int end = candidate.getRange().map(range -> range.end.line).orElse(start);
            int distance = line >= start && line <= end ? 0 : Math.min(Math.abs(line - start), Math.abs(line - end)) + 1;
            if (best == null || distance < bestDistance) {
                best = candidate;
                bestDistance = distance;
            }
        }
        if (best == null) {
            throw new IllegalArgumentException("chatunitest_target_method_not_found:" + expectedClass + ":" + expectedName);
        }
        return best;
    }

    private static Map<String, LinkedHashSet<String>> collectDependencies(
            CallableDeclaration<?> focal,
            int[] counters
    ) {
        Map<String, LinkedHashSet<String>> dependencies = new LinkedHashMap<>();
        for (Parameter parameter : focal.getParameters()) {
            try {
                Type type = parameter.getType();
                if (type.isPrimitiveType()) {
                    continue;
                }
                if (type.isArrayType()) {
                    String dependentType = parameter.resolve().getType().asArrayType().getComponentType().describe();
                    dependencies.computeIfAbsent(dependentType, ignored -> new LinkedHashSet<>());
                    continue;
                }
                String rawType = type.asString().split("<", 2)[0];
                if (rawType.endsWith("Map") || rawType.endsWith("List") || rawType.endsWith("Set")) {
                    continue;
                }
                if (type.getChildNodes().size() == 1) {
                    String dependentType = parameter.resolve().describeType();
                    dependencies.computeIfAbsent(dependentType, ignored -> new LinkedHashSet<>());
                }
            } catch (Exception ignored) {
                counters[0]++;
            }
        }

        for (MethodCallExpr call : focal.findAll(MethodCallExpr.class)) {
            try {
                ResolvedMethodDeclaration method = call.resolve();
                String dependentType = method.declaringType().getQualifiedName();
                String signature = resolvedSignature(method);
                dependencies.computeIfAbsent(dependentType, ignored -> new LinkedHashSet<>()).add(signature);
            } catch (Exception ignored) {
                counters[1]++;
            }
        }
        return dependencies;
    }

    private static String resolvedSignature(ResolvedMethodDeclaration method) {
        StringBuilder signature = new StringBuilder(method.getName()).append('(');
        for (int i = 0; i < method.getNumberOfParams(); i++) {
            String parameterType = method.getParam(i).getType().describe();
            if (parameterType.contains(".")) {
                parameterType = parameterType.substring(parameterType.lastIndexOf('.') + 1);
            }
            if (i > 0) {
                signature.append(", ");
            }
            signature.append(parameterType);
        }
        return signature.append(')').toString();
    }

    private static String simpleName(String name) {
        if (name == null || name.isBlank()) {
            return "";
        }
        String normalized = name.replace('$', '.');
        return normalized.substring(normalized.lastIndexOf('.') + 1);
    }

    public static final class Request {
        public String sourcePath;
        public String targetClassName;
        public String targetMethodName;
        public int targetStartLine;
        public List<String> classpathEntries = new ArrayList<>();
        public List<String> sourceRoots = new ArrayList<>();
    }

    public static final class Result {
        public String status;
        public String targetSignature;
        public String dependencyMode;
        public int parameterResolutionFailures;
        public int methodResolutionFailures;
        public List<Dependency> dependentMethods = new ArrayList<>();
        public List<Dependency> constructorDependencies = new ArrayList<>();
    }

    public static final class Dependency {
        public String className;
        public Set<String> methodSignatures = new LinkedHashSet<>();
    }
}
