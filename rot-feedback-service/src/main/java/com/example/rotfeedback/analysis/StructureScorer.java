package com.example.rotfeedback.analysis;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.springframework.stereotype.Component;

/**
 * Weighted structural scorer for SQL profile trees.
 */
@Component
public final class StructureScorer {
    private final StructureScoringProperties props;

    public StructureScorer(StructureScoringProperties props) {
        this.props = props;
    }

    public ScoreResult compare(SqlProfileTree pred, SqlProfileTree gold) {
        if (pred == null || gold == null) {
            return new ScoreResult(0.0, "low", List.of(), "Cannot compute structure score without both trees.");
        }
        NodeScore root = scoreNode(pred, gold);
        List<Mismatch> mismatches = new ArrayList<>(root.mismatches);
        mismatches.sort(Comparator.comparingDouble((Mismatch m) -> m.weight).reversed());
        LinkedHashSet<String> errorCodes = new LinkedHashSet<>();
        StringBuilder hint = new StringBuilder();
        for (Mismatch m : mismatches) {
            errorCodes.add(m.code);
            if (hint.length() > 0) {
                hint.append(' ');
            }
            hint.append(m.message);
        }
        double finalScore = round4(root.score);
        String tier = resolveTier(finalScore);
        return new ScoreResult(finalScore, tier, new ArrayList<>(errorCodes), hint.toString().trim());
    }

    private NodeScore scoreNode(SqlProfileTree pred, SqlProfileTree gold) {
        LocalScore local = scoreLocal(pred.localProfile(), gold.localProfile());
        ChildScore child = scoreChildren(pred.children(), gold.children());
        double alphaLocal = usesLocalProfile(pred, gold) ? clamp(props.getAlphaLocal(), 0.0, 1.0) : 0.0;
        double total = alphaLocal * local.score + (1.0 - alphaLocal) * child.score;
        List<Mismatch> merged = new ArrayList<>(local.mismatches);
        merged.addAll(child.mismatches);
        return new NodeScore(total, merged);
    }

    private static boolean usesLocalProfile(SqlProfileTree pred, SqlProfileTree gold) {
        return "SELECT".equals(pred.nodeType()) && "SELECT".equals(gold.nodeType());
    }

    private ChildScore scoreChildren(List<SqlProfileTree> predChildren, List<SqlProfileTree> goldChildren) {
        if (goldChildren == null || goldChildren.isEmpty()) {
            return new ChildScore((predChildren == null || predChildren.isEmpty()) ? 1.0 : 0.8, List.of());
        }
        if (predChildren == null || predChildren.isEmpty()) {
            return new ChildScore(
                    0.0,
                    List.of(new Mismatch("SUBQUERY_OR_CTE_MISSING", 0.08, "Missing expected subquery/CTE structure.")));
        }

        Set<Integer> usedPred = new HashSet<>();
        double sum = 0.0;
        int matched = 0;
        List<Mismatch> mismatches = new ArrayList<>();

        for (int gi = 0; gi < goldChildren.size(); gi++) {
            SqlProfileTree g = goldChildren.get(gi);
            int bestIdx = -1;
            double best = -1.0;
            NodeScore bestNodeScore = null;
            for (int pi = 0; pi < predChildren.size(); pi++) {
                if (usedPred.contains(pi)) {
                    continue;
                }
                SqlProfileTree p = predChildren.get(pi);
                if (!canMatch(p, g)) {
                    continue;
                }
                NodeScore scored = scoreNode(p, g);
                double s = scored.score;
                if (s > best) {
                    best = s;
                    bestIdx = pi;
                    bestNodeScore = scored;
                }
            }
            if (bestIdx >= 0) {
                usedPred.add(bestIdx);
                sum += best;
                matched++;
                if (bestNodeScore != null) {
                    mismatches.addAll(bestNodeScore.mismatches);
                }
            } else {
                mismatches.add(new Mismatch("SUBQUERY_MISSING", 0.09, "Expected subquery branch is missing."));
            }
        }
        if (usedPred.size() < predChildren.size()) {
            mismatches.add(
                    new Mismatch(
                            "EXTRA_SUBQUERY_OR_CTE", 0.04, "Predicted SQL contains extra subquery/CTE branches."));
        }
        if (matched == 0) {
            return new ChildScore(0.0, mismatches);
        }
        double score = sum / Math.max(goldChildren.size(), predChildren.size());
        return new ChildScore(score, mismatches);
    }

    private static boolean canMatch(SqlProfileTree pred, SqlProfileTree gold) {
        if ("CTE".equals(pred.nodeType()) && "CTE".equals(gold.nodeType())) {
            if (pred.cteName() == null || gold.cteName() == null) {
                return true;
            }
            return pred.cteName().equalsIgnoreCase(gold.cteName());
        }
        return pred.nodeType().equals(gold.nodeType());
    }

    private LocalScore scoreLocal(SqlStructureProfile pred, SqlStructureProfile gold) {
        Map<String, Double> sim = new HashMap<>();
        sim.put("join", jaccard(pred.joinSignatures(), gold.joinSignatures()));
        sim.put("where", jaccard(pred.wherePredicates(), gold.wherePredicates()));
        sim.put("select", jaccard(pred.selectSignatures(), gold.selectSignatures()));
        sim.put("group", jaccard(pred.groupByColumns(), gold.groupByColumns()));
        sim.put("order", jaccard(pred.orderBySignatures(), gold.orderBySignatures()));
        sim.put("table", jaccard(pred.tables(), gold.tables()));
        sim.put("distinct", pred.distinct() == gold.distinct() ? 1.0 : 0.0);
        sim.put(
                "counts",
                (numericSim(pred.joinCount(), gold.joinCount())
                                + numericSim(pred.selectItemCount(), gold.selectItemCount()))
                        / 2.0);

        double wJoin = clamp(props.getWeightJoin(), 0.0, 1.0);
        double wWhere = clamp(props.getWeightWhere(), 0.0, 1.0);
        double wSelect = clamp(props.getWeightSelect(), 0.0, 1.0);
        double wGroup = clamp(props.getWeightGroup(), 0.0, 1.0);
        double wOrder = clamp(props.getWeightOrder(), 0.0, 1.0);
        double wTable = clamp(props.getWeightTable(), 0.0, 1.0);
        double wDistinct = clamp(props.getWeightDistinct(), 0.0, 1.0);
        double wCounts = clamp(props.getWeightCounts(), 0.0, 1.0);
        double norm = wJoin + wWhere + wSelect + wGroup + wOrder + wTable + wDistinct + wCounts;
        if (norm <= 0.0) {
            norm = 1.0;
        }

        double score =
                (sim.get("join") * wJoin
                                + sim.get("where") * wWhere
                                + sim.get("select") * wSelect
                                + sim.get("group") * wGroup
                                + sim.get("order") * wOrder
                                + sim.get("table") * wTable
                                + sim.get("distinct") * wDistinct
                                + sim.get("counts") * wCounts)
                        / norm;

        List<Mismatch> mismatches = new ArrayList<>();
        if (!gold.joinSignatures().isEmpty() && sim.get("join") < clamp(props.getThresholdJoin(), 0.0, 1.0)) {
            mismatches.add(new Mismatch("JOIN_KEY_MISMATCH", wJoin, "JOIN keys/conditions look different from reference."));
        }
        if (!gold.wherePredicates().isEmpty() && sim.get("where") < clamp(props.getThresholdWhere(), 0.0, 1.0)) {
            mismatches.add(new Mismatch("WHERE_ERROR", wWhere, "WHERE predicates differ from expected template."));
        }
        if (!gold.selectSignatures().isEmpty() && sim.get("select") < clamp(props.getThresholdSelect(), 0.0, 1.0)) {
            mismatches.add(new Mismatch("SELECT_ERROR", wSelect, "SELECT projection differs from reference."));
        }
        if (!gold.groupByColumns().isEmpty() && sim.get("group") < clamp(props.getThresholdGroup(), 0.0, 1.0)) {
            mismatches.add(new Mismatch("GROUP_BY_ERROR", wGroup, "GROUP BY columns are not aligned with reference."));
        }
        if (!gold.orderBySignatures().isEmpty() && sim.get("order") < clamp(props.getThresholdOrder(), 0.0, 1.0)) {
            mismatches.add(new Mismatch("ORDER_BY_MISMATCH", wOrder, "ORDER BY shape appears inconsistent."));
        }
        if (!gold.tables().isEmpty() && sim.get("table") < clamp(props.getThresholdTable(), 0.0, 1.0)) {
            mismatches.add(new Mismatch("FROM_OR_JOIN_TABLE_MISMATCH", wTable, "FROM/JOIN tables differ from expected."));
        }
        if (gold.distinct() != pred.distinct()) {
            mismatches.add(new Mismatch("DISTINCT_MISMATCH", wDistinct, "DISTINCT usage does not match reference."));
        }
        if (Math.abs(pred.joinCount() - gold.joinCount()) > 0 && gold.joinCount() > 0) {
            mismatches.add(new Mismatch("JOIN_MISSING", wCounts / 2.0, "JOIN count differs from reference."));
        }
        return new LocalScore(score, mismatches);
    }

    private static double jaccard(Set<String> a, Set<String> b) {
        if ((a == null || a.isEmpty()) && (b == null || b.isEmpty())) {
            return 1.0;
        }
        if (a == null || b == null || a.isEmpty() || b.isEmpty()) {
            return 0.0;
        }
        Set<String> i = new HashSet<>(a);
        i.retainAll(b);
        Set<String> u = new HashSet<>(a);
        u.addAll(b);
        return u.isEmpty() ? 1.0 : ((double) i.size() / (double) u.size());
    }

    private static double numericSim(int pred, int gold) {
        int base = Math.max(1, gold);
        return 1.0 - Math.min(1.0, Math.abs(pred - gold) / (double) base);
    }

    private static double round4(double x) {
        return Math.round(x * 10000.0) / 10000.0;
    }

    private static double clamp(double x, double min, double max) {
        return Math.max(min, Math.min(max, x));
    }

    private String resolveTier(double score) {
        double high = clamp(props.getTierHigh(), 0.0, 1.0);
        double medium = clamp(props.getTierMedium(), 0.0, 1.0);
        if (medium > high) {
            medium = high;
        }
        if (score >= high) {
            return "high";
        }
        if (score >= medium) {
            return "medium";
        }
        return "low";
    }

    private record LocalScore(double score, List<Mismatch> mismatches) {}

    private record NodeScore(double score, List<Mismatch> mismatches) {}

    private record ChildScore(double score, List<Mismatch> mismatches) {}

    private record Mismatch(String code, double weight, String message) {}

    public record ScoreResult(double similarity, String tier, List<String> errors, String hint) {}
}
