package com.example.rotfeedback.analysis;

import net.sf.jsqlparser.expression.Expression;
import net.sf.jsqlparser.expression.Function;
import net.sf.jsqlparser.expression.operators.relational.ExistsExpression;
import net.sf.jsqlparser.schema.Table;
import net.sf.jsqlparser.statement.Statement;
import net.sf.jsqlparser.statement.select.AllColumns;
import net.sf.jsqlparser.statement.select.AllTableColumns;
import net.sf.jsqlparser.statement.select.FromItem;
import net.sf.jsqlparser.statement.select.Join;
import net.sf.jsqlparser.statement.select.OrderByElement;
import net.sf.jsqlparser.statement.select.ParenthesisFromItem;
import net.sf.jsqlparser.statement.select.PlainSelect;
import net.sf.jsqlparser.statement.select.Select;
import net.sf.jsqlparser.statement.select.SelectBody;
import net.sf.jsqlparser.statement.select.SelectExpressionItem;
import net.sf.jsqlparser.statement.select.SelectItem;
import net.sf.jsqlparser.statement.select.SetOperationList;
import net.sf.jsqlparser.statement.select.SubJoin;
import net.sf.jsqlparser.statement.select.SubSelect;

import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Extracts a coarse structural profile from a {@link PlainSelect}. MVP heuristic (not a full ROT).
 *
 * <p>Targets JSQLParser 4.6 API ({@code SelectBody}, {@code SubSelect}, {@code ParenthesisFromItem}, …).
 */
public final class SqlStructureExtractor {

    private SqlStructureExtractor() {}

    public static PlainSelect firstPlainSelect(Statement statement) {
        if (!(statement instanceof Select)) {
            return null;
        }
        return firstPlainSelect(((Select) statement).getSelectBody());
    }

    private static PlainSelect firstPlainSelect(SelectBody body) {
        if (body == null) {
            return null;
        }
        if (body instanceof PlainSelect ps) {
            return ps;
        }
        if (body instanceof SetOperationList sol) {
            for (SelectBody b : sol.getSelects()) {
                PlainSelect found = firstPlainSelect(b);
                if (found != null) {
                    return found;
                }
            }
        }
        return null;
    }

    public static SqlStructureProfile extract(PlainSelect ps) {
        if (ps == null) {
            return SqlStructureProfile.empty();
        }
        Set<String> tables = new HashSet<>();
        Set<String> joinSignatures = new LinkedHashSet<>();
        Set<String> joinTypes = new LinkedHashSet<>();
        if (ps.getFromItem() != null) {
            collectFromTables(ps.getFromItem(), tables);
        }
        List<Join> joins = ps.getJoins();
        int joinCount = joins == null ? 0 : joins.size();
        if (joins != null) {
            for (Join j : joins) {
                String jt = joinType(j);
                joinTypes.add(jt);
                if (j.getRightItem() != null) {
                    collectFromTables(j.getRightItem(), tables);
                }
                for (String p : PredicateNormalizer.normalizeConjunction(j.getOnExpression())) {
                    joinSignatures.add(jt + " " + p);
                }
            }
        }

        List<SelectItem> items = ps.getSelectItems();
        int selectCount = items == null ? 0 : items.size();
        boolean agg = false;
        Set<String> selectSignatures = new LinkedHashSet<>();
        if (items != null) {
            for (SelectItem si : items) {
                if (si instanceof AllColumns) {
                    selectSignatures.add("*");
                    continue;
                }
                if (si instanceof AllTableColumns atc) {
                    selectSignatures.add(
                            atc.getTable().getFullyQualifiedName().replace("\"", "").replace("`", "").toLowerCase(Locale.ROOT)
                                    + ".*");
                    continue;
                }
                if (si instanceof SelectExpressionItem sei) {
                    selectSignatures.add(PredicateNormalizer.normalizeExpressionSignature(sei.getExpression()));
                    if (containsAggregate(sei.getExpression())) {
                        agg = true;
                    }
                }
            }
        }

        boolean hasWhere = ps.getWhere() != null;
        Set<String> wherePredicates = PredicateNormalizer.normalizeConjunction(ps.getWhere());
        Set<String> whereColumns = PredicateNormalizer.extractColumns(ps.getWhere());
        boolean hasGroup = false;
        Set<String> groupByColumns = new LinkedHashSet<>();
        if (ps.getGroupBy() != null && ps.getGroupBy().getGroupByExpressionList() != null) {
            var gel = ps.getGroupBy().getGroupByExpressionList().getExpressions();
            hasGroup = gel != null && !gel.isEmpty();
            if (gel != null) {
                for (Expression e : gel) {
                    groupByColumns.add(PredicateNormalizer.normalizeExpressionSignature(e));
                }
            }
        }
        boolean hasHaving = ps.getHaving() != null;
        Set<String> havingPredicates = PredicateNormalizer.normalizeConjunction(ps.getHaving());
        boolean hasOrder = ps.getOrderByElements() != null && !ps.getOrderByElements().isEmpty();
        Set<String> orderBySignatures = new LinkedHashSet<>();
        if (ps.getOrderByElements() != null) {
            for (OrderByElement obe : ps.getOrderByElements()) {
                orderBySignatures.add(
                        PredicateNormalizer.normalizeExpressionSignature(obe.getExpression())
                                + (obe.isAscDescPresent() ? (obe.isAsc() ? " asc" : " desc") : ""));
            }
        }
        boolean hasLimit = ps.getLimit() != null || ps.getOffset() != null;
        boolean distinct = ps.getDistinct() != null;

        return new SqlStructureProfile(
                joinCount,
                selectCount,
                hasWhere,
                hasGroup,
                hasHaving,
                hasOrder,
                hasLimit,
                agg,
                distinct,
                tables,
                selectSignatures,
                wherePredicates,
                whereColumns,
                joinSignatures,
                joinTypes,
                groupByColumns,
                havingPredicates,
                orderBySignatures);
    }

    @SuppressWarnings("rawtypes")
    private static void collectFromTables(FromItem fromItem, Set<String> out) {
        if (fromItem == null) {
            return;
        }
        if (fromItem instanceof Table table) {
            out.add(normalizeTableName(table));
            return;
        }
        if (fromItem instanceof ParenthesisFromItem paren) {
            collectFromTables(paren.getFromItem(), out);
            return;
        }
        if (fromItem instanceof SubJoin subJoin) {
            collectFromTables(subJoin.getLeft(), out);
            List joinList = subJoin.getJoinList();
            if (joinList != null) {
                for (Object o : joinList) {
                    if (o instanceof Join j) {
                        collectFromTables(j.getRightItem(), out);
                    }
                }
            }
            return;
        }
        if (fromItem instanceof SubSelect sub) {
            PlainSelect inner = firstPlainSelect(sub.getSelectBody());
            if (inner != null) {
                SqlStructureProfile p = extract(inner);
                out.addAll(p.tables());
            }
        }
    }

    private static String normalizeTableName(Table table) {
        String n = table.getFullyQualifiedName();
        if (n == null || n.isBlank()) {
            n = table.getName();
        }
        if (n == null) {
            return "";
        }
        return n.replace("\"", "").replace("`", "").toLowerCase();
    }

    private static boolean containsAggregate(Expression expr) {
        if (expr == null) {
            return false;
        }
        if (expr instanceof Function fn) {
            if (fn.isDistinct()) {
                return true;
            }
            String name = fn.getName();
            if (name != null) {
                String u = name.toUpperCase();
                if (u.equals("COUNT")
                        || u.equals("SUM")
                        || u.equals("AVG")
                        || u.equals("MIN")
                        || u.equals("MAX")
                        || u.equals("GROUP_CONCAT")
                        || u.equals("STRING_AGG")) {
                    return true;
                }
            }
        }
        if (expr instanceof ExistsExpression ex) {
            return containsAggregate(ex.getRightExpression());
        }
        if (expr instanceof net.sf.jsqlparser.expression.operators.conditional.AndExpression andEx) {
            return containsAggregate(andEx.getLeftExpression()) || containsAggregate(andEx.getRightExpression());
        }
        if (expr instanceof net.sf.jsqlparser.expression.operators.conditional.OrExpression orEx) {
            return containsAggregate(orEx.getLeftExpression()) || containsAggregate(orEx.getRightExpression());
        }
        return false;
    }

    private static String joinType(Join join) {
        if (join == null) {
            return "join";
        }
        if (join.isLeft()) {
            return "left";
        }
        if (join.isRight()) {
            return "right";
        }
        if (join.isFull()) {
            return "full";
        }
        if (join.isCross()) {
            return "cross";
        }
        if (join.isInner()) {
            return "inner";
        }
        return "join";
    }
}
