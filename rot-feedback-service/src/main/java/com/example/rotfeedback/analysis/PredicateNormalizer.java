package com.example.rotfeedback.analysis;

import net.sf.jsqlparser.expression.Expression;

import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * String-based predicate normalizer used for stable structure matching.
 */
public final class PredicateNormalizer {
    private static final Pattern SINGLE_QUOTED = Pattern.compile("'([^']|'')*'");
    private static final Pattern DOUBLE_QUOTED = Pattern.compile("\"([^\"]|\"\")*\"");
    private static final Pattern NUMBER = Pattern.compile("(?<![\\w.])-?\\d+(?:\\.\\d+)?(?![\\w.])");
    private static final Pattern SPACE = Pattern.compile("\\s+");
    private static final Pattern PREDICATE_OPERATOR =
            Pattern.compile(
                    "^(.*?)\\s*(=|<>|!=|>=|<=|>|<|like|in|between|is\\s+null|is\\s+not\\s+null)\\b(.*)$",
                    Pattern.CASE_INSENSITIVE);
    private static final Pattern IDENTIFIER =
            Pattern.compile("([a-z_][a-z0-9_$]*\\.)?[a-z_][a-z0-9_$]*", Pattern.CASE_INSENSITIVE);

    private static final Set<String> KEYWORDS =
            Set.of(
                    "and",
                    "or",
                    "in",
                    "like",
                    "between",
                    "is",
                    "null",
                    "not",
                    "exists",
                    "case",
                    "when",
                    "then",
                    "else",
                    "end",
                    "as",
                    "on",
                    "true",
                    "false",
                    "distinct");

    private PredicateNormalizer() {}

    public static Set<String> normalizeConjunction(Expression expr) {
        if (expr == null) {
            return Set.of();
        }
        String raw = expr.toString();
        if (raw == null || raw.isBlank()) {
            return Set.of();
        }
        String[] chunks = raw.split("(?i)\\s+AND\\s+");
        Set<String> out = new LinkedHashSet<>();
        Arrays.stream(chunks)
                .map(String::trim)
                .filter(s -> !s.isEmpty())
                .map(PredicateNormalizer::normalizePredicate)
                .forEach(out::add);
        return out;
    }

    public static Set<String> extractColumns(Expression expr) {
        if (expr == null) {
            return Set.of();
        }
        Set<String> out = new LinkedHashSet<>();
        for (String p : normalizeConjunction(expr)) {
            String left = leftSide(p);
            if (left != null && !left.isBlank()) {
                String c = normalizeIdentifier(left);
                if (!c.isBlank() && !KEYWORDS.contains(c)) {
                    out.add(c);
                }
            } else {
                Matcher m = IDENTIFIER.matcher(p);
                while (m.find()) {
                    String id = normalizeIdentifier(m.group());
                    if (!id.isBlank() && !KEYWORDS.contains(id)) {
                        out.add(id);
                    }
                }
            }
        }
        return out;
    }

    public static String normalizeExpressionSignature(Expression expr) {
        if (expr == null) {
            return "";
        }
        return cleanup(expr.toString());
    }

    private static String normalizePredicate(String s) {
        String cleaned = cleanup(s);
        Matcher m = PREDICATE_OPERATOR.matcher(cleaned);
        if (!m.matches()) {
            return cleaned;
        }
        String left = normalizeIdentifier(m.group(1));
        String op = SPACE.matcher(m.group(2).toLowerCase(Locale.ROOT)).replaceAll(" ").trim();
        String right = m.group(3) == null ? "" : m.group(3).trim();
        if ("=".equals(op) && !right.isEmpty()) {
            String rightMaybeId = normalizeIdentifier(right);
            if (!rightMaybeId.isBlank() && rightMaybeId.compareTo(left) < 0) {
                return rightMaybeId + " = " + left;
            }
        }
        if (op.startsWith("is ")) {
            return left + " " + op;
        }
        if ("between".equals(op)) {
            return left + " between ? and ?";
        }
        if ("in".equals(op)) {
            return left + " in (?)";
        }
        if (right.isEmpty()) {
            return left + " " + op;
        }
        return left + " " + op + " ?";
    }

    private static String cleanup(String in) {
        String s = in == null ? "" : in;
        s = s.replace('`', ' ').replace('"', ' ');
        s = SINGLE_QUOTED.matcher(s).replaceAll("?");
        s = DOUBLE_QUOTED.matcher(s).replaceAll("?");
        s = NUMBER.matcher(s).replaceAll("?");
        s = s.toLowerCase(Locale.ROOT);
        s = SPACE.matcher(s).replaceAll(" ").trim();
        return s;
    }

    private static String leftSide(String predicate) {
        Matcher m = PREDICATE_OPERATOR.matcher(predicate);
        if (!m.matches()) {
            return null;
        }
        return m.group(1);
    }

    private static String normalizeIdentifier(String s) {
        if (s == null) {
            return "";
        }
        String t = s.replace("`", "").replace("\"", "").trim().toLowerCase(Locale.ROOT);
        t = t.replaceAll("\\s+", "");
        while (t.startsWith("(") && t.endsWith(")") && t.length() > 2) {
            t = t.substring(1, t.length() - 1).trim();
        }
        return t;
    }
}
