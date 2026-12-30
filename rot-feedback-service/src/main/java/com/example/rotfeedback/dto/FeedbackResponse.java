package com.example.rotfeedback.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.fasterxml.jackson.databind.annotation.JsonNaming;

import java.util.List;

/**
 * Python client reads {@code feedback}, {@code parse_ok}, {@code errors}, {@code hint}.
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
@JsonNaming(PropertyNamingStrategies.SnakeCaseStrategy.class)
public class FeedbackResponse {

    /**
     * Appended to every {@code feedback} string so round-2 generation matches training format
     * (thinking block + single SQL tag), aligned with Python {@code extract_sql}.
     */
    private static final String OUTPUT_FORMAT_SUFFIX =
            "Revise your previous answer for SQLite. Put step-by-step reasoning inside <think>...</think>, then output exactly one corrected SQLite query inside <sql>...</sql>. Do not output any text outside those tags.";

    private String feedback;
    private Boolean parseOk;
    private List<String> errors;
    private String hint;
    private Double similarity;
    private String tier;

    /** Trims {@code body} and appends {@link #OUTPUT_FORMAT_SUFFIX} once (idempotent if suffix already present). */
    static String withOutputFormatSuffix(String body) {
        if (body == null) {
            return null;
        }
        String t = body.trim();
        if (t.isEmpty()) {
            return t;
        }
        if (t.contains("Revise your previous answer for SQLite.")) {
            return t;
        }
        return t + " " + OUTPUT_FORMAT_SUFFIX;
    }

    public static FeedbackResponse ok(String feedback) {
        return ok(feedback, null, null);
    }

    public static FeedbackResponse ok(String feedback, Double similarity, String tier) {
        FeedbackResponse r = new FeedbackResponse();
        r.feedback = withOutputFormatSuffix(feedback);
        r.parseOk = true;
        r.similarity = similarity;
        r.tier = tier;
        return r;
    }

    public static FeedbackResponse parseFailure(String hint) {
        FeedbackResponse r = new FeedbackResponse();
        r.parseOk = false;
        r.hint = hint;
        r.feedback =
                withOutputFormatSuffix(
                        "Feedback: your previous SQL could not be parsed or validated against the schema. "
                                + hint
                                + " Fix the syntax and identifiers first.");
        return r;
    }

    public static FeedbackResponse structural(List<String> errors, String hint, String feedback) {
        return structural(errors, hint, feedback, null, null);
    }

    public static FeedbackResponse structural(
            List<String> errors, String hint, String feedback, Double similarity, String tier) {
        FeedbackResponse r = new FeedbackResponse();
        r.errors = errors;
        r.hint = hint;
        r.feedback = withOutputFormatSuffix(feedback);
        r.parseOk = true;
        r.similarity = similarity;
        r.tier = tier;
        return r;
    }

    public String getFeedback() {
        return feedback;
    }

    public void setFeedback(String feedback) {
        this.feedback = feedback;
    }

    public Boolean getParseOk() {
        return parseOk;
    }

    public void setParseOk(Boolean parseOk) {
        this.parseOk = parseOk;
    }

    public List<String> getErrors() {
        return errors;
    }

    public void setErrors(List<String> errors) {
        this.errors = errors;
    }

    public String getHint() {
        return hint;
    }

    public void setHint(String hint) {
        this.hint = hint;
    }

    public Double getSimilarity() {
        return similarity;
    }

    public void setSimilarity(Double similarity) {
        this.similarity = similarity;
    }

    public String getTier() {
        return tier;
    }

    public void setTier(String tier) {
        this.tier = tier;
    }
}
