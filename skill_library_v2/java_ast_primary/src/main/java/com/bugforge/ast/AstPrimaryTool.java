package com.bugforge.ast;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.github.javaparser.ParserConfiguration;
import com.github.javaparser.ParseProblemException;
import com.github.javaparser.StaticJavaParser;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.Node;
import com.github.javaparser.ast.body.BodyDeclaration;
import com.github.javaparser.ast.body.ClassOrInterfaceDeclaration;
import com.github.javaparser.ast.body.ConstructorDeclaration;
import com.github.javaparser.ast.body.EnumConstantDeclaration;
import com.github.javaparser.ast.body.EnumDeclaration;
import com.github.javaparser.ast.body.FieldDeclaration;
import com.github.javaparser.ast.body.MethodDeclaration;
import com.github.javaparser.ast.body.Parameter;
import com.github.javaparser.ast.body.VariableDeclarator;
import com.github.javaparser.ast.expr.AssignExpr;
import com.github.javaparser.ast.expr.BinaryExpr;
import com.github.javaparser.ast.expr.ConditionalExpr;
import com.github.javaparser.ast.expr.FieldAccessExpr;
import com.github.javaparser.ast.expr.MethodCallExpr;
import com.github.javaparser.ast.expr.NameExpr;
import com.github.javaparser.ast.expr.ObjectCreationExpr;
import com.github.javaparser.ast.expr.UnaryExpr;
import com.github.javaparser.ast.expr.VariableDeclarationExpr;
import com.github.javaparser.ast.stmt.BlockStmt;
import com.github.javaparser.ast.stmt.ExpressionStmt;
import com.github.javaparser.ast.stmt.ForEachStmt;
import com.github.javaparser.ast.stmt.ForStmt;
import com.github.javaparser.ast.stmt.IfStmt;
import com.github.javaparser.ast.stmt.ReturnStmt;
import com.github.javaparser.ast.stmt.Statement;
import com.github.javaparser.ast.stmt.ThrowStmt;
import com.github.javaparser.ast.stmt.WhileStmt;
import com.github.javaparser.ast.type.ClassOrInterfaceType;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

public class AstPrimaryTool {
    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Expected exactly one request json path.");
        }
        StaticJavaParser.setConfiguration(
                new ParserConfiguration().setLanguageLevel(ParserConfiguration.LanguageLevel.BLEEDING_EDGE)
        );
        Request request = OBJECT_MAPPER.readValue(Path.of(args[0]).toFile(), Request.class);
        Response response = process(request);
        OBJECT_MAPPER.writeValue(System.out, response);
    }

    private static Response process(Request request) {
        Response response = new Response();
        response.parser = "javaparser_primary_v2";
        SourceModel beforeModel = parseSource(request.beforeSourcePath, response.errors, "before");
        SourceModel afterModel = parseSource(request.afterSourcePath, response.errors, "after");

        for (BlockRequest block : request.blocks) {
            BlockResult blockResult = new BlockResult();
            blockResult.blockId = block.blockId;
            blockResult.beforeNodes = beforeModel == null ? List.of() : beforeModel.extractRegular(block.beforeStart, block.beforeEnd);
            blockResult.afterNodes = afterModel == null ? List.of() : afterModel.extractRegular(block.afterStart, block.afterEnd);
            blockResult.beforeSupportNodes = beforeModel == null ? List.of() : beforeModel.extractSupport(block.beforeStart, block.beforeEnd);
            blockResult.afterSupportNodes = afterModel == null ? List.of() : afterModel.extractSupport(block.afterStart, block.afterEnd);
            response.blockResults.add(blockResult);
        }

        if (Boolean.TRUE.equals(request.includeSourceIndex)) {
            response.beforeIndex = beforeModel == null ? null : beforeModel.buildFileIndex(Boolean.TRUE.equals(request.includeEnumConstantMethods));
            response.afterIndex = afterModel == null ? null : afterModel.buildFileIndex(Boolean.TRUE.equals(request.includeEnumConstantMethods));
        }
        return response;
    }

    private static SourceModel parseSource(String sourcePath, List<String> errors, String side) {
        if (sourcePath == null || sourcePath.isBlank()) {
            return null;
        }
        try {
            String code = Files.readString(Path.of(sourcePath));
            CompilationUnit compilationUnit = StaticJavaParser.parse(code);
            return new SourceModel(compilationUnit);
        } catch (IOException | ParseProblemException ex) {
            errors.add(side + "_parse_failed: " + ex.getMessage());
            return null;
        }
    }

    static class SourceModel {
        private final CompilationUnit compilationUnit;
        private final List<CandidateNode> candidates = new ArrayList<>();

        SourceModel(CompilationUnit compilationUnit) {
            this.compilationUnit = compilationUnit;
            collectCandidates(compilationUnit);
        }

        List<NodePayload> extractRegular(Integer startLine, Integer endLine) {
            if (startLine == null && endLine == null) {
                return List.of();
            }
            int start = startLine == null ? endLine : startLine;
            int end = endLine == null ? startLine : endLine;
            if (start == 0 || end == 0) {
                return List.of();
            }

            List<CandidateNode> overlappingStatements = new ArrayList<>();
            for (CandidateNode candidate : candidates) {
                if (!candidate.supportLike && candidate.statementLike && candidate.overlaps(start, end)) {
                    overlappingStatements.add(candidate);
                }
            }
            List<CandidateNode> selected = new ArrayList<>();
            if (!overlappingStatements.isEmpty()) {
                overlappingStatements.sort(Comparator
                        .comparingInt((CandidateNode item) -> item.endLine - item.startLine)
                        .thenComparingInt(item -> -item.priority)
                        .thenComparingInt(item -> item.startLine));
                for (CandidateNode candidate : overlappingStatements) {
                    if (selected.stream().noneMatch(existing -> existing.sameRangeAndType(candidate))) {
                        selected.add(candidate);
                    }
                }
            } else {
                List<CandidateNode> overlappingExpressions = new ArrayList<>();
                for (CandidateNode candidate : candidates) {
                    if (!candidate.supportLike && !candidate.statementLike && candidate.overlaps(start, end)) {
                        overlappingExpressions.add(candidate);
                    }
                }
                overlappingExpressions.sort(Comparator
                        .comparingInt((CandidateNode item) -> item.endLine - item.startLine)
                        .thenComparingInt(item -> -item.priority)
                        .thenComparingInt(item -> item.startLine));
                if (!overlappingExpressions.isEmpty()) {
                    selected.add(overlappingExpressions.get(0));
                }
            }

            List<NodePayload> payloads = new ArrayList<>();
            for (CandidateNode candidate : selected) {
                payloads.add(candidate.toPayload());
            }
            return payloads;
        }

        List<NodePayload> extractSupport(Integer startLine, Integer endLine) {
            if (startLine == null && endLine == null) {
                return List.of();
            }
            int start = startLine == null ? endLine : startLine;
            int end = endLine == null ? startLine : endLine;
            if (start == 0 || end == 0) {
                return List.of();
            }

            List<CandidateNode> selected = new ArrayList<>();
            for (CandidateNode candidate : candidates) {
                if (candidate.supportLike && candidate.overlaps(start, end)) {
                    if (selected.stream().noneMatch(existing -> existing.sameRangeAndType(candidate))) {
                        selected.add(candidate);
                    }
                }
            }
            selected.sort(Comparator
                    .comparingInt((CandidateNode item) -> item.startLine)
                    .thenComparingInt(item -> item.endLine - item.startLine)
                    .thenComparingInt(item -> -item.priority));

            List<NodePayload> payloads = new ArrayList<>();
            for (CandidateNode candidate : selected) {
                payloads.add(candidate.toPayload());
            }
            return payloads;
        }

        FileIndex buildFileIndex(boolean includeEnumConstantMethods) {
            FileIndex index = new FileIndex();
            index.packageName = compilationUnit.getPackageDeclaration()
                    .map(declaration -> declaration.getNameAsString())
                    .orElse("");
            compilationUnit.getImports().forEach(declaration -> {
                index.imports.add((declaration.isStatic() ? "static " : "") + declaration.getNameAsString() + (declaration.isAsterisk() ? ".*" : ""));
            });
            for (ClassOrInterfaceDeclaration classDeclaration : compilationUnit.findAll(ClassOrInterfaceDeclaration.class)) {
                index.classes.add(buildClassPayload(classDeclaration));
            }
            for (EnumDeclaration enumDeclaration : compilationUnit.findAll(EnumDeclaration.class)) {
                index.classes.add(buildEnumPayload(enumDeclaration, includeEnumConstantMethods));
            }
            index.classes.sort(Comparator.comparingInt(item -> item.startLine == null ? Integer.MAX_VALUE : item.startLine));
            return index;
        }

        private ClassPayload buildClassPayload(ClassOrInterfaceDeclaration classDeclaration) {
            ClassPayload payload = new ClassPayload();
            payload.className = classDeclaration.getNameAsString();
            payload.kind = classDeclaration.isInterface() ? "interface" : "class";
            payload.startLine = beginLine(classDeclaration);
            payload.endLine = endLine(classDeclaration);
            payload.declaration = payload.kind + " " + payload.className;
            payload.superClassHint = classDeclaration.getExtendedTypes().isEmpty()
                    ? null
                    : renderTypes(classDeclaration.getExtendedTypes());
            for (ClassOrInterfaceType type : classDeclaration.getImplementedTypes()) {
                payload.implementedInterfaces.add(type.asString());
            }

            Set<String> fieldNames = new LinkedHashSet<>();
            Set<String> constantNames = new LinkedHashSet<>();
            for (FieldDeclaration fieldDeclaration : classDeclaration.getFields()) {
                for (VariableDeclarator variable : fieldDeclaration.getVariables()) {
                    FieldPayload fieldPayload = buildFieldPayload(fieldDeclaration, variable);
                    payload.fields.add(fieldPayload);
                    fieldNames.add(fieldPayload.name);
                    if (Boolean.TRUE.equals(fieldPayload.isConstant)) {
                        constantNames.add(fieldPayload.name);
                    }
                }
            }

            for (ConstructorDeclaration constructorDeclaration : classDeclaration.getConstructors()) {
                payload.methods.add(buildConstructorPayload(constructorDeclaration, fieldNames, constantNames));
            }
            for (MethodDeclaration methodDeclaration : classDeclaration.getMethods()) {
                payload.methods.add(buildMethodPayload(methodDeclaration, fieldNames, constantNames));
            }

            payload.fields.sort(Comparator.comparingInt(item -> item.startLine == null ? Integer.MAX_VALUE : item.startLine));
            payload.methods.sort(Comparator.comparingInt(item -> item.startLine == null ? Integer.MAX_VALUE : item.startLine));
            return payload;
        }

        private ClassPayload buildEnumPayload(EnumDeclaration enumDeclaration, boolean includeEnumConstantMethods) {
            ClassPayload payload = new ClassPayload();
            payload.className = enumDeclaration.getNameAsString();
            payload.kind = "enum";
            payload.startLine = beginLine(enumDeclaration);
            payload.endLine = endLine(enumDeclaration);
            payload.declaration = "enum " + payload.className;
            payload.superClassHint = null;
            for (ClassOrInterfaceType type : enumDeclaration.getImplementedTypes()) {
                payload.implementedInterfaces.add(type.asString());
            }

            Set<String> fieldNames = new LinkedHashSet<>();
            Set<String> constantNames = new LinkedHashSet<>();
            for (EnumConstantDeclaration enumConstant : enumDeclaration.getEntries()) {
                FieldPayload constantPayload = buildEnumConstantPayload(enumDeclaration, enumConstant);
                payload.fields.add(constantPayload);
                fieldNames.add(constantPayload.name);
                constantNames.add(constantPayload.name);
            }
            for (FieldDeclaration fieldDeclaration : enumDeclaration.getFields()) {
                for (VariableDeclarator variable : fieldDeclaration.getVariables()) {
                    FieldPayload fieldPayload = buildFieldPayload(fieldDeclaration, variable);
                    payload.fields.add(fieldPayload);
                    fieldNames.add(fieldPayload.name);
                    if (Boolean.TRUE.equals(fieldPayload.isConstant)) {
                        constantNames.add(fieldPayload.name);
                    }
                }
            }
            for (MethodDeclaration methodDeclaration : enumDeclaration.getMethods()) {
                MethodPayload method = buildMethodPayload(methodDeclaration, fieldNames, constantNames);
                method.ownerClass = enumDeclaration.getNameAsString();
                payload.methods.add(method);
            }
            if (includeEnumConstantMethods) {
                for (EnumConstantDeclaration enumConstant : enumDeclaration.getEntries()) {
                    Set<String> constantFieldNames = new LinkedHashSet<>(fieldNames);
                    for (BodyDeclaration<?> member : enumConstant.getClassBody()) {
                        if (member.isFieldDeclaration()) {
                            member.asFieldDeclaration().getVariables().forEach(variable ->
                                    constantFieldNames.add(variable.getNameAsString()));
                        }
                    }
                    String ownerClass = enumDeclaration.getNameAsString() + "." + enumConstant.getNameAsString();
                    for (BodyDeclaration<?> member : enumConstant.getClassBody()) {
                        if (member.isMethodDeclaration()) {
                            MethodPayload method = buildMethodPayload(
                                    member.asMethodDeclaration(), constantFieldNames, constantNames);
                            method.ownerClass = ownerClass;
                            payload.methods.add(method);
                        }
                    }
                }
            }

            payload.fields.sort(Comparator.comparingInt(item -> item.startLine == null ? Integer.MAX_VALUE : item.startLine));
            payload.methods.sort(Comparator.comparingInt(item -> item.startLine == null ? Integer.MAX_VALUE : item.startLine));
            return payload;
        }

        private FieldPayload buildFieldPayload(FieldDeclaration fieldDeclaration, VariableDeclarator variable) {
            FieldPayload payload = new FieldPayload();
            payload.name = variable.getNameAsString();
            payload.type = variable.getType().asString();
            payload.declaration = fieldDeclaration.toString();
            payload.startLine = beginLine(fieldDeclaration);
            payload.endLine = endLine(fieldDeclaration);
            payload.isStatic = fieldDeclaration.isStatic();
            payload.isFinal = fieldDeclaration.isFinal();
            payload.isConstant = fieldDeclaration.isStatic() && fieldDeclaration.isFinal();
            return payload;
        }

        private FieldPayload buildEnumConstantPayload(EnumDeclaration enumDeclaration, EnumConstantDeclaration enumConstant) {
            FieldPayload payload = new FieldPayload();
            payload.name = enumConstant.getNameAsString();
            payload.type = enumDeclaration.getNameAsString();
            payload.declaration = enumConstant.toString();
            payload.startLine = beginLine(enumConstant);
            payload.endLine = endLine(enumConstant);
            payload.isStatic = true;
            payload.isFinal = true;
            payload.isConstant = true;
            return payload;
        }

        private MethodPayload buildMethodPayload(
                MethodDeclaration methodDeclaration,
                Collection<String> fieldNames,
                Collection<String> constantNames
        ) {
            MethodPayload payload = new MethodPayload();
            payload.name = methodDeclaration.getNameAsString();
            payload.signature = methodSignature(methodDeclaration);
            payload.returnType = methodDeclaration.getType().asString();
            payload.declaration = methodDeclaration.getDeclarationAsString(false, false, false);
            payload.startLine = beginLine(methodDeclaration);
            payload.endLine = endLine(methodDeclaration);
            for (Parameter parameter : methodDeclaration.getParameters()) {
                payload.parameterNames.add(parameter.getNameAsString());
                payload.parameterTypes.add(parameter.getType().asString());
            }
            MethodAnalysis analysis = analyzeMethodBlock(methodDeclaration.getBody(), fieldNames, constantNames, payload.parameterNames);
            payload.localVariableNames.addAll(analysis.localVariableNames);
            payload.directFieldRefs.addAll(analysis.directFieldRefs);
            payload.directMethodCalls.addAll(analysis.directMethodCalls);
            payload.directConstantRefs.addAll(analysis.directConstantRefs);
            return payload;
        }

        private MethodPayload buildConstructorPayload(
                ConstructorDeclaration constructorDeclaration,
                Collection<String> fieldNames,
                Collection<String> constantNames
        ) {
            MethodPayload payload = new MethodPayload();
            payload.name = constructorDeclaration.getNameAsString();
            payload.signature = constructorSignature(constructorDeclaration);
            payload.returnType = "constructor";
            payload.declaration = constructorDeclaration.getDeclarationAsString(false, false, false);
            payload.startLine = beginLine(constructorDeclaration);
            payload.endLine = endLine(constructorDeclaration);
            for (Parameter parameter : constructorDeclaration.getParameters()) {
                payload.parameterNames.add(parameter.getNameAsString());
                payload.parameterTypes.add(parameter.getType().asString());
            }
            MethodAnalysis analysis = analyzeMethodBlock(Optional.of(constructorDeclaration.getBody()), fieldNames, constantNames, payload.parameterNames);
            payload.localVariableNames.addAll(analysis.localVariableNames);
            payload.directFieldRefs.addAll(analysis.directFieldRefs);
            payload.directMethodCalls.addAll(analysis.directMethodCalls);
            payload.directConstantRefs.addAll(analysis.directConstantRefs);
            return payload;
        }

        private MethodAnalysis analyzeMethodBlock(
                Optional<BlockStmt> optionalBody,
                Collection<String> fieldNames,
                Collection<String> constantNames,
                Collection<String> parameterNames
        ) {
            MethodAnalysis analysis = new MethodAnalysis();
            if (optionalBody.isEmpty()) {
                return analysis;
            }
            Set<String> fieldNameSet = new LinkedHashSet<>(fieldNames);
            Set<String> constantNameSet = new LinkedHashSet<>(constantNames);
            Set<String> localNames = new LinkedHashSet<>(parameterNames);

            BlockStmt body = optionalBody.get();
            body.findAll(VariableDeclarator.class).forEach(variableDeclarator -> {
                analysis.localVariableNames.add(variableDeclarator.getNameAsString());
            });
            localNames.addAll(analysis.localVariableNames);

            body.findAll(MethodCallExpr.class).forEach(methodCallExpr -> {
                analysis.directMethodCalls.add(methodCallExpr.getNameAsString());
            });
            body.findAll(NameExpr.class).forEach(nameExpr -> {
                String name = nameExpr.getNameAsString();
                if (constantNameSet.contains(name)) {
                    analysis.directConstantRefs.add(name);
                    return;
                }
                if (fieldNameSet.contains(name) && !localNames.contains(name)) {
                    analysis.directFieldRefs.add(name);
                }
            });
            body.findAll(FieldAccessExpr.class).forEach(fieldAccessExpr -> {
                String name = fieldAccessExpr.getNameAsString();
                if (constantNameSet.contains(name)) {
                    analysis.directConstantRefs.add(name);
                    return;
                }
                if (fieldNameSet.contains(name)) {
                    analysis.directFieldRefs.add(name);
                }
            });
            return analysis;
        }

        private void collectCandidates(Node root) {
            root.walk(node -> {
                if (!node.getRange().isPresent()) {
                    return;
                }
                CandidateNode candidate = buildCandidate(node);
                if (candidate != null) {
                    candidates.add(candidate);
                }
            });
        }

        private CandidateNode buildCandidate(Node node) {
            if (node instanceof MethodDeclaration) {
                return fromNode(node, true, true, 32, parentContext(node));
            }
            if (node instanceof ConstructorDeclaration) {
                return fromNode(node, true, true, 30, parentContext(node));
            }
            if (node instanceof FieldDeclaration) {
                return fromNode(node, true, true, 28, "<class_scope>");
            }
            if (node instanceof IfStmt) {
                return fromNode(node, true, false, 20, parentContext(node));
            }
            if (node instanceof ReturnStmt) {
                return fromNode(node, true, false, 20, "early_return");
            }
            if (node instanceof ThrowStmt) {
                return fromNode(node, true, false, 20, "exception_path");
            }
            if (node instanceof ExpressionStmt) {
                return fromNode(node, true, false, 16, parentContext(node));
            }
            if (node instanceof Statement && !(node instanceof BlockStmt)) {
                return fromNode(node, true, false, 12, parentContext(node));
            }
            if (node instanceof AssignExpr) {
                return fromNode(node, false, false, 14, parentContext(node));
            }
            if (node instanceof MethodCallExpr) {
                return fromNode(node, false, false, 14, parentContext(node));
            }
            if (node instanceof VariableDeclarationExpr) {
                return fromNode(node, false, false, 10, parentContext(node));
            }
            if (node instanceof BinaryExpr || node instanceof ConditionalExpr || node instanceof UnaryExpr || node instanceof ObjectCreationExpr) {
                return fromNode(node, false, false, 8, parentContext(node));
            }
            return null;
        }

        private CandidateNode fromNode(Node node, boolean statementLike, boolean supportLike, int priority, String parentContext) {
            int startLine = node.getRange().get().begin.line;
            int endLine = node.getRange().get().end.line;
            String focusMethodSignature = extractMethodSignature(node);
            String focusClassName = extractClassName(node);
            return new CandidateNode(
                    node.getClass().getSimpleName(),
                    startLine,
                    endLine,
                    node.toString(),
                    statementLike,
                    supportLike,
                    priority,
                    focusMethodSignature,
                    focusClassName,
                    parentContext
            );
        }

        private String extractMethodSignature(Node node) {
            if (node instanceof MethodDeclaration) {
                return methodSignature((MethodDeclaration) node);
            }
            if (node instanceof ConstructorDeclaration) {
                return constructorSignature((ConstructorDeclaration) node);
            }
            Optional<MethodDeclaration> method = node.findAncestor(MethodDeclaration.class);
            if (method.isPresent()) {
                return methodSignature(method.get());
            }
            Optional<ConstructorDeclaration> constructor = node.findAncestor(ConstructorDeclaration.class);
            return constructor.map(SourceModel::constructorSignature).orElse("<class_scope>");
        }

        private String extractClassName(Node node) {
            Optional<ClassOrInterfaceDeclaration> classDeclaration = node.findAncestor(ClassOrInterfaceDeclaration.class);
            if (classDeclaration.isPresent()) {
                return classDeclaration.get().getNameAsString();
            }
            Optional<EnumDeclaration> enumDeclaration = node.findAncestor(EnumDeclaration.class);
            return enumDeclaration.map(item -> item.getNameAsString()).orElse("<compilation_unit>");
        }

        private static String methodSignature(MethodDeclaration method) {
            List<String> params = new ArrayList<>();
            method.getParameters().forEach(parameter -> {
                String rendered = parameter.getType().asString();
                if (parameter.isVarArgs()) {
                    rendered = rendered + "...";
                }
                params.add(rendered);
            });
            return method.getNameAsString() + "(" + String.join(", ", params) + ")";
        }

        private static String constructorSignature(ConstructorDeclaration constructor) {
            List<String> params = new ArrayList<>();
            constructor.getParameters().forEach(parameter -> {
                String rendered = parameter.getType().asString();
                if (parameter.isVarArgs()) {
                    rendered = rendered + "...";
                }
                params.add(rendered);
            });
            return constructor.getNameAsString() + "(" + String.join(", ", params) + ")";
        }

        private static String parentContext(Node node) {
            if (node instanceof IfStmt) {
                return "guard_clause";
            }
            if (node.findAncestor(ForStmt.class).isPresent() || node.findAncestor(ForEachStmt.class).isPresent() || node.findAncestor(WhileStmt.class).isPresent()) {
                return "loop_body";
            }
            Optional<IfStmt> ifAncestor = node.findAncestor(IfStmt.class);
            if (ifAncestor.isPresent()) {
                IfStmt ifStmt = ifAncestor.get();
                if (ifStmt.getThenStmt().isAncestorOf(node) || ifStmt.getElseStmt().map(item -> item.isAncestorOf(node)).orElse(false)) {
                    return "branch_body";
                }
                return "guard_clause";
            }
            if (node.findAncestor(ReturnStmt.class).isPresent()) {
                return "early_return";
            }
            if (node.findAncestor(ThrowStmt.class).isPresent()) {
                return "exception_path";
            }
            return "method_body";
        }

        private static Integer beginLine(Node node) {
            return node.getRange().map(range -> range.begin.line).orElse(null);
        }

        private static Integer endLine(Node node) {
            return node.getRange().map(range -> range.end.line).orElse(null);
        }

        private static String renderTypes(List<ClassOrInterfaceType> types) {
            List<String> rendered = new ArrayList<>();
            for (ClassOrInterfaceType type : types) {
                rendered.add(type.asString());
            }
            return String.join(", ", rendered);
        }
    }

    static class MethodAnalysis {
        final LinkedHashSet<String> localVariableNames = new LinkedHashSet<>();
        final LinkedHashSet<String> directFieldRefs = new LinkedHashSet<>();
        final LinkedHashSet<String> directMethodCalls = new LinkedHashSet<>();
        final LinkedHashSet<String> directConstantRefs = new LinkedHashSet<>();
    }

    static class CandidateNode {
        final String nodeType;
        final int startLine;
        final int endLine;
        final String code;
        final boolean statementLike;
        final boolean supportLike;
        final int priority;
        final String focusMethodSignature;
        final String focusClassName;
        final String parentContext;

        CandidateNode(
                String nodeType,
                int startLine,
                int endLine,
                String code,
                boolean statementLike,
                boolean supportLike,
                int priority,
                String focusMethodSignature,
                String focusClassName,
                String parentContext
        ) {
            this.nodeType = nodeType;
            this.startLine = startLine;
            this.endLine = endLine;
            this.code = code;
            this.statementLike = statementLike;
            this.supportLike = supportLike;
            this.priority = priority;
            this.focusMethodSignature = focusMethodSignature;
            this.focusClassName = focusClassName;
            this.parentContext = parentContext;
        }

        boolean overlaps(int start, int end) {
            return startLine <= end && endLine >= start;
        }

        boolean sameRangeAndType(CandidateNode other) {
            return startLine == other.startLine && endLine == other.endLine && nodeType.equals(other.nodeType);
        }

        NodePayload toPayload() {
            NodePayload payload = new NodePayload();
            payload.nodeType = nodeType;
            payload.startLine = startLine;
            payload.endLine = endLine;
            payload.code = code;
            payload.statementLike = statementLike;
            payload.supportLike = supportLike;
            payload.priority = priority;
            payload.focusMethodSignature = focusMethodSignature;
            payload.focusClassName = focusClassName;
            payload.parentControlContext = parentContext;
            return payload;
        }
    }

    public static class Request {
        public String beforeSourcePath;
        public String afterSourcePath;
        public List<BlockRequest> blocks = List.of();
        public Boolean includeSourceIndex = Boolean.FALSE;
        public Boolean includeEnumConstantMethods = Boolean.FALSE;
    }

    public static class BlockRequest {
        public String blockId;
        public Integer beforeStart;
        public Integer beforeEnd;
        public Integer afterStart;
        public Integer afterEnd;
    }

    public static class Response {
        public String parser;
        public List<BlockResult> blockResults = new ArrayList<>();
        public List<String> errors = new ArrayList<>();
        public FileIndex beforeIndex;
        public FileIndex afterIndex;
    }

    public static class BlockResult {
        public String blockId;
        public List<NodePayload> beforeNodes = List.of();
        public List<NodePayload> afterNodes = List.of();
        public List<NodePayload> beforeSupportNodes = List.of();
        public List<NodePayload> afterSupportNodes = List.of();
    }

    public static class NodePayload {
        public String nodeType;
        public Integer startLine;
        public Integer endLine;
        public String code;
        public Boolean statementLike;
        public Boolean supportLike;
        public Integer priority;
        public String focusMethodSignature;
        public String focusClassName;
        public String parentControlContext;
    }

    public static class FileIndex {
        public String packageName = "";
        public List<String> imports = new ArrayList<>();
        public List<ClassPayload> classes = new ArrayList<>();
    }

    public static class ClassPayload {
        public String className;
        public String kind;
        public Integer startLine;
        public Integer endLine;
        public String declaration;
        public String superClassHint;
        public List<String> implementedInterfaces = new ArrayList<>();
        public List<FieldPayload> fields = new ArrayList<>();
        public List<MethodPayload> methods = new ArrayList<>();
    }

    public static class FieldPayload {
        public String name;
        public String type;
        public String declaration;
        public Integer startLine;
        public Integer endLine;
        public Boolean isStatic;
        public Boolean isFinal;
        public Boolean isConstant;
    }

    public static class MethodPayload {
        public String signature;
        public String name;
        public String returnType;
        public String ownerClass;
        public String declaration;
        public Integer startLine;
        public Integer endLine;
        public List<String> parameterNames = new ArrayList<>();
        public List<String> parameterTypes = new ArrayList<>();
        public List<String> localVariableNames = new ArrayList<>();
        public List<String> directFieldRefs = new ArrayList<>();
        public List<String> directMethodCalls = new ArrayList<>();
        public List<String> directConstantRefs = new ArrayList<>();
    }
}
