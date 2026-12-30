package com.example.rotfeedback.service;

import com.example.rotfeedback.analysis.SqlStructureExtractor;
import com.example.rotfeedback.analysis.SqlProfileTree;
import com.example.rotfeedback.analysis.SqlProfileTreeBuilder;
import com.example.rotfeedback.analysis.SqlStructureProfile;
import com.example.rotfeedback.analysis.StructureScorer;
import com.example.rotfeedback.dto.FeedbackRequest;
import com.example.rotfeedback.dto.FeedbackResponse;
import com.example.rotfeedback.dto.GoldRotCache;
import com.fasterxml.jackson.databind.ObjectMapper;
import net.sf.jsqlparser.JSQLParserException;
import net.sf.jsqlparser.parser.CCJSqlParserUtil;
import net.sf.jsqlparser.statement.Statement;
import net.sf.jsqlparser.statement.select.PlainSelect;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

@Service
public class RotFeedbackService {

    private final ObjectMapper objectMapper = new ObjectMapper();
    private final StructureScorer structureScorer;

    public RotFeedbackService(StructureScorer structureScorer) {
        this.structureScorer = structureScorer;
    }

    public FeedbackResponse analyze(FeedbackRequest req) {
        String predSql = blankToNull(req.getPredSql());
        String goldSql = blankToNull(req.getGoldSql());

        if (predSql == null) {
            return FeedbackResponse.parseFailure("Empty pred_sql. ");
        }

        Statement predStmt;
        PlainSelect predPs;
        try {
            predStmt = CCJSqlParserUtil.parse(predSql);
            predPs = SqlStructureExtractor.firstPlainSelect(predStmt);
            if (predPs == null) {
                return FeedbackResponse.parseFailure("Not a plain SELECT (e.g. UNION only). ");
            }
        } catch (JSQLParserException e) {
            return FeedbackResponse.parseFailure(
                    "Parse error: " + e.getMessage().replace('\n', ' ') + ". ");
        }

        SqlStructureProfile pred = SqlStructureExtractor.extract(predPs);
        SqlProfileTree predTree = SqlProfileTreeBuilder.build(predStmt);
        SqlStructureProfile goldParsed =
                goldSql != null ? profileFromSql(goldSql) : SqlStructureProfile.empty();
        SqlProfileTree goldTree = goldSql != null ? treeFromSql(goldSql) : null;
        GoldRotCache cache = parseGoldRot(req.getGoldRot());
        SqlStructureProfile gold = mergeGold(goldParsed, cache);

        if (goldSql == null && cache == null) {
            return FeedbackResponse.ok(
                    "Feedback: no reference SQL was provided, so only basic syntax can be checked. Revise your previous answer carefully.");
        }

        List<String> errors = new ArrayList<>();
        StringBuilder hint = new StringBuilder();

        double similarity = 0.0;
        String tier = null;
        if (goldTree != null) {
            StructureScorer.ScoreResult score = structureScorer.compare(predTree, goldTree);
            similarity = score.similarity();
            tier = score.tier();
            errors.addAll(score.errors());
            if (score.hint() != null && !score.hint().isBlank()) {
                hint.append(score.hint()).append(' ');
            }
        } else {
            // Gold-only-cache mode: keep old fallback logic based on coarse profile.
            if (gold.joinCount() > pred.joinCount()) {
                errors.add("JOIN_MISSING");
                hint.append("Reference needs more JOIN(s). ");
            }
            if (!pred.tables().containsAll(gold.tables()) && !gold.tables().isEmpty()) {
                errors.add("FROM_OR_JOIN_TABLE_MISMATCH");
                hint.append("Check FROM / JOIN tables vs expected. ");
            }
            if (gold.hasWhere() && !pred.hasWhere()) {
                errors.add("WHERE_ERROR");
                hint.append("Add or fix WHERE filters. ");
            }
            if (gold.hasGroupBy() && !pred.hasGroupBy()) {
                errors.add("GROUP_BY_ERROR");
                hint.append("Add or fix GROUP BY. ");
            }
            if (gold.hasAggregate() && !pred.hasAggregate()) {
                errors.add("AGGREGATE_ERROR");
                hint.append("Check aggregate functions (COUNT/SUM/AVG/…). ");
            }
            if (gold.selectItemCount() > 0
                    && pred.selectItemCount() > 0
                    && Math.abs(gold.selectItemCount() - pred.selectItemCount()) >= 2) {
                errors.add("SELECT_ERROR");
                hint.append("SELECT list size likely wrong. ");
            }
        }

        if (errors.isEmpty()) {
            return FeedbackResponse.ok(
                    compactSuccessFeedback(goldTree != null, similarity, tier),
                    goldTree != null ? similarity : null,
                    tier);
        }

        String hintText = hint.toString().trim();
        String feedback = compactStructuralFeedback(errors, hintText, goldTree != null, similarity, tier);
        return FeedbackResponse.structural(errors, hintText, feedback, goldTree != null ? similarity : null, tier);
    }

    private static String compactSuccessFeedback(boolean hasScore, double similarity, String tier) {
        StringBuilder sb = new StringBuilder("Feedback: your previous SQL is structurally close to the reference.");
        if (hasScore) {
            sb.append(" similarity=").append(similarity);
            if (tier != null && !tier.isBlank()) {
                sb.append(", tier=").append(tier);
            }
            sb.append('.');
        }
        sb.append(" Keep the overall structure, then double-check literals, aliases, and ORDER BY.");
        return sb.toString();
    }

    private static String compactStructuralFeedback(
            List<String> errors, String hint, boolean hasScore, double similarity, String tier) {
        StringBuilder sb = new StringBuilder("Feedback: your previous SQL has structural issues: ");
        sb.append(String.join(", ", errors)).append('.');
        if (hint != null && !hint.isBlank()) {
            sb.append(' ').append(hint.trim());
        }
        if (hasScore) {
            sb.append(" similarity=").append(similarity);
            if (tier != null && !tier.isBlank()) {
                sb.append(", tier=").append(tier);
            }
            sb.append('.');
        }
        sb.append(" Revise your previous answer using these issues.");
        return sb.toString();
    }

    private static SqlStructureProfile profileFromSql(String sql) {
        try {
            Statement stmt = CCJSqlParserUtil.parse(sql);
            PlainSelect ps = SqlStructureExtractor.firstPlainSelect(stmt);
            if (ps == null) {
                return SqlStructureProfile.empty();
            }
            return SqlStructureExtractor.extract(ps);
        } catch (JSQLParserException e) {
            return SqlStructureProfile.empty();
        }
    }

    private GoldRotCache parseGoldRot(String goldRot) {
        if (goldRot == null || goldRot.isBlank()) {
            return null;
        }
        String s = goldRot.trim();
        try {
            if (s.startsWith("{")) {
                return objectMapper.readValue(s, GoldRotCache.class);
            }
        } catch (Exception ignored) {
            return null;
        }
        return null;
    }

    private static SqlStructureProfile mergeGold(SqlStructureProfile parsed, GoldRotCache c) {
        if (c == null) {
            return parsed;
        }
        int jc = nz(c.getJoinCount(), parsed.joinCount());
        int sc = nz(c.getSelectCount(), parsed.selectItemCount());
        boolean hw = nb(c.getHasWhere(), parsed.hasWhere());
        boolean hg = nb(c.getHasGroupBy(), parsed.hasGroupBy());
        boolean ha = nb(c.getHasAggregate(), parsed.hasAggregate());
        Set<String> tables = parsed.tables();
        if (c.getTableCount() != null && c.getTableCount() > 0 && tables.isEmpty()) {
            // no table names from parse; keep empty set
        }
        return new SqlStructureProfile(
                jc,
                sc,
                hw,
                hg,
                parsed.hasHaving(),
                parsed.hasOrderBy(),
                parsed.hasLimit(),
                ha,
                parsed.distinct(),
                tables,
                parsed.selectSignatures(),
                parsed.wherePredicates(),
                parsed.whereColumns(),
                parsed.joinSignatures(),
                parsed.joinTypes(),
                parsed.groupByColumns(),
                parsed.havingPredicates(),
                parsed.orderBySignatures());
    }

    private static SqlProfileTree treeFromSql(String sql) {
        try {
            Statement stmt = CCJSqlParserUtil.parse(sql);
            return SqlProfileTreeBuilder.build(stmt);
        } catch (JSQLParserException e) {
            return null;
        }
    }

    private static int nz(Integer a, int b) {
        return a != null ? a : b;
    }

    private static boolean nb(Boolean a, boolean b) {
        return a != null ? a : b;
    }

    private static String blankToNull(String s) {
        if (s == null) {
            return null;
        }
        String t = s.trim();
        return t.isEmpty() ? null : t;
    }
}
